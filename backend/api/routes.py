import logging
import os
import time
import uuid
import shutil
import json
from typing import List
from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException, BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from sqlalchemy.orm import selectinload

from database.session import get_db
from database.models import Dataset, Document, ChatHistory, ReflectionLog, ChunkMetadata, Session
from schemas.schemas import (
    DatasetCreate, DatasetResponse, DocumentResponse, 
    ChatRequest, ChatResponse, ChunkData, ReflectionData, SessionUpdate
)
from services.ingestion import process_document
from services.retrieval import retrieval_service
from services.generation import generation_service
from services.reflection import reflection_service
from services.vector_store import vector_store
from services import memory as memory_service
from services.observability import get_observability_data
from services.llm_client import check_llm_health
from core.config import settings

router = APIRouter()
logger = logging.getLogger(__name__)

@router.post("/datasets", response_model=DatasetResponse)
async def create_dataset(dataset: DatasetCreate, db: AsyncSession = Depends(get_db)):
    db_dataset = Dataset(name=dataset.name)
    db.add(db_dataset)
    await db.commit()
    await db.refresh(db_dataset)
    return DatasetResponse(
        id=db_dataset.id, 
        name=db_dataset.name, 
        created_at=db_dataset.created_at,
        document_count=0,
        chunk_count=0
    )

@router.get("/datasets", response_model=List[DatasetResponse])
async def get_datasets(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Dataset))
    datasets = result.scalars().all()
    
    response = []
    for d in datasets:
        # Count documents
        doc_count = await db.scalar(select(func.count()).select_from(Document).where(Document.dataset_id == d.id))
        
        # Count chunks
        chunk_count = await db.scalar(
            select(func.count()).select_from(ChunkMetadata)
            .join(Document, ChunkMetadata.document_id == Document.id)
            .where(Document.dataset_id == d.id)
        )
        
        response.append(DatasetResponse(
            id=d.id, 
            name=d.name, 
            created_at=d.created_at, 
            document_count=doc_count or 0, 
            chunk_count=chunk_count or 0
        ))
    return response

@router.delete("/datasets/{dataset_id}")
async def delete_dataset(dataset_id: int, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Dataset).where(Dataset.id == dataset_id))
    dataset = result.scalar_one_or_none()
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
        
    # Get all distinct embedding models used by this dataset's documents
    models_result = await db.execute(select(Document.embedding_model).where(Document.dataset_id == dataset_id).distinct())
    embedding_models = [m for m in models_result.scalars().all() if m]
    if not embedding_models:
        embedding_models = ["BAAI/bge-small-en-v1.5"]
        
    # Delete points from Qdrant for each collection
    for model in embedding_models:
        await vector_store.delete_dataset_points(dataset_id, model)
        
    # Delete from Postgres (CASCADE will handle documents, chunks, etc)
    await db.delete(dataset)
    await db.commit()
    
    return {"message": "Dataset deleted successfully"}

@router.get("/health/llm")
async def llm_health():
    """Check connectivity and model availability for the configured OpenAI-compatible LLM server."""
    return await check_llm_health()

@router.get("/observability")
async def observability(db: AsyncSession = Depends(get_db)):
    """Full telemetry stats, mean confidence, first-pass rate, query traces, and memory status."""
    return await get_observability_data(db)

@router.get("/stats")
async def get_stats(db: AsyncSession = Depends(get_db)):
    total_datasets = await db.scalar(select(func.count()).select_from(Dataset))
    total_documents = await db.scalar(select(func.count()).select_from(Document))
    avg_conf = await db.scalar(select(func.avg(ReflectionLog.confidence)))
    
    return {
        "totalDatasets": total_datasets or 0,
        "totalDocuments": total_documents or 0,
        "avgConfidence": f"{round((avg_conf or 0) * 100)}%"
    }

@router.post("/documents/upload", response_model=DocumentResponse)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    dataset_id: int = Form(...),
    chunk_size: int = Form(None),
    chunk_overlap: int = Form(None),
    chunk_method: str = Form("recursive"),
    embedding_model: str = Form("BAAI/bge-small-en-v1.5"),
    db: AsyncSession = Depends(get_db)
):
    # Verify dataset exists
    result = await db.execute(select(Dataset).where(Dataset.id == dataset_id))
    if not result.scalar_one_or_none():
        raise HTTPException(status_code=404, detail="Dataset not found")
        
    temp_dir = "temp_uploads"
    os.makedirs(temp_dir, exist_ok=True)
    file_path = os.path.join(temp_dir, f"{uuid.uuid4()}_{file.filename}")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    # We await the process directly for simplicity, but could be background
    try:
        db_doc = await process_document(
            db=db, 
            dataset_id=dataset_id, 
            file_name=file.filename, 
            file_path=file_path, 
            file_type=file.content_type,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chunk_method=chunk_method,
            embedding_model=embedding_model
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

    return DocumentResponse(
        id=db_doc.id,
        dataset_id=db_doc.dataset_id,
        file_name=db_doc.file_name,
        file_type=db_doc.file_type,
        uploaded_at=db_doc.uploaded_at
    )

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, db: AsyncSession = Depends(get_db)):
    t_chat = time.perf_counter()
    # Load or create session (uses requested session_id if provided)
    session = await memory_service.get_or_create_session(request.dataset_id, db, session_id=request.session_id)
    logger.info(
        "[Chat] Start dataset=%s | session=%s | query=%r",
        request.dataset_id,
        session.id,
        request.query[:120],
    )
    
    # Load memory context (summary + entities + recent messages)
    memory_context = await memory_service.load_memory_context(session, db)
    
    current_query = request.query
    reflections = []
    
    # Fetch unique embedding models used in this dataset
    models_result = await db.execute(select(Document.embedding_model).where(Document.dataset_id == request.dataset_id).distinct())
    embedding_models = [m for m in models_result.scalars().all() if m]
    if not embedding_models:
        embedding_models = ["BAAI/bge-small-en-v1.5"]

    # Self-RAG Loop
    for iteration in range(settings.MAX_REFLECTION_ITERATIONS):
        logger.info("[Chat] Iteration %d/%d | query=%r", iteration + 1, settings.MAX_REFLECTION_ITERATIONS, current_query[:120])
        # 1. Retrieve & Rerank
        retrieved_chunks = await retrieval_service.retrieve_and_rerank(
            query=current_query, 
            dataset_id=request.dataset_id,
            embedding_models=embedding_models
        )
        
        context_text = "\n\n".join([f"Source: {c['file_name']}\n{c['content']}" for c in retrieved_chunks])
        
        # 2. Generate Draft Answer (with memory context)
        try:
            draft_answer = await generation_service.generate_answer(current_query, context_text, memory_context)
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e))
        
        # 3. Reflection
        try:
            reflection_result = await reflection_service.evaluate_and_reflect(
                query=current_query, 
                context=context_text, 
                draft_answer=draft_answer
            )
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e))
        
        reflection_data = ReflectionData(
            iteration=iteration + 1,
            retrieved_chunks=[ChunkData(**c) for c in retrieved_chunks],
            draft_answer=draft_answer,
            is_supported=reflection_result.get("supported", False),
            confidence=reflection_result.get("confidence", 0.0),
            retrieve_again=reflection_result.get("retrieve_again", False),
            new_query=reflection_result.get("new_query"),
            reason=reflection_result.get("reason", "")
        )
        reflections.append(reflection_data)
        
        # 4. Check if we need to loop
        if reflection_data.is_supported or not reflection_data.retrieve_again or iteration == settings.MAX_REFLECTION_ITERATIONS - 1:
            break
            
        # Update query for next iteration
        current_query = reflection_data.new_query or request.query

    # Final Answer
    final_answer = reflections[-1].draft_answer
    
    # If not supported, override the answer based on grounding requirements
    overridden = False
    if not reflections[-1].is_supported and reflections[-1].confidence < 0.5:
        final_answer = "I could not find sufficient evidence in the uploaded documents."
        overridden = True

    # Save message + update memory (triggers summarizer every N turns)
    chat_hist = await memory_service.save_message(session, request.query, final_answer, db)
    await memory_service.update_memory(session, db)

    # Save reflections to DB using the request-specific ChatHistory record
    reflection_logs = []
    for r in reflections:
        db_reflection = ReflectionLog(
            chat_id=chat_hist.id,
            iteration=r.iteration,
            retrieved_chunks=json.dumps([c.dict() for c in r.retrieved_chunks]),
            draft_answer=r.draft_answer,
            is_supported=r.is_supported,
            confidence=r.confidence,
            retrieve_again=r.retrieve_again,
            new_query=r.new_query,
            reason=r.reason
        )
        reflection_logs.append(db_reflection)
        
    db.add_all(reflection_logs)
    await db.commit()
    logger.info(
        "[Chat] Done session=%s | iterations=%d | supported=%s | conf=%.2f | overridden=%s | total=%.0fms",
        session.id,
        len(reflections),
        reflections[-1].is_supported,
        reflections[-1].confidence,
        overridden,
        (time.perf_counter() - t_chat) * 1000,
    )
    return ChatResponse(
        session_id=session.id,
        answer=final_answer,
        sources=reflections[-1].retrieved_chunks,
        reflections=reflections,
        chat_id=chat_hist.id
    )


@router.get("/datasets/{dataset_id}/sessions")
async def get_dataset_sessions(dataset_id: int, db: AsyncSession = Depends(get_db)):
    """List all chat sessions for a dataset."""
    sessions = await memory_service.get_sessions_for_dataset(dataset_id, db)
    return [
        {
            "id": s.id,
            "dataset_id": s.dataset_id,
            "title": s.title or "New Conversation",
            "turn_count": s.turn_count or 0,
            "created_at": s.created_at,
            "updated_at": s.updated_at
        }
        for s in sessions
    ]


@router.post("/datasets/{dataset_id}/sessions")
async def create_dataset_session(dataset_id: int, db: AsyncSession = Depends(get_db)):
    """Create a new chat session for a dataset."""
    session = await memory_service.create_session(dataset_id, db)
    return {
        "id": session.id,
        "dataset_id": session.dataset_id,
        "title": session.title,
        "turn_count": session.turn_count,
        "created_at": session.created_at,
        "updated_at": session.updated_at
    }


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str, db: AsyncSession = Depends(get_db)):
    """Delete a chat session and all its messages."""
    deleted = await memory_service.delete_session(session_id, db)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"message": "Session deleted successfully"}


@router.put("/sessions/{session_id}")
async def rename_session(session_id: str, payload: SessionUpdate, db: AsyncSession = Depends(get_db)):
    """Rename a chat session."""
    session = await memory_service.rename_session(session_id, payload.title, db)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return {
        "id": session.id,
        "title": session.title,
        "updated_at": session.updated_at
    }



@router.get("/sessions/{session_id}/messages")
async def get_session_messages(session_id: str, db: AsyncSession = Depends(get_db)):
    """Load full chat history for a session along with Self-RAG reflection logs."""
    result = await db.execute(
        select(ChatHistory)
        .options(selectinload(ChatHistory.reflections))
        .where(ChatHistory.session_id == session_id)
        .order_by(ChatHistory.created_at.asc())
    )
    messages = result.scalars().all()

    output = []
    for m in messages:
        # User message
        output.append({
            "role": "user",
            "content": m.user_query,
            "id": str(m.id) + "_q"
        })

        # Parse reflection logs
        parsed_reflections = []
        for r in m.reflections:
            chunks = json.loads(r.retrieved_chunks) if r.retrieved_chunks else []
            parsed_reflections.append({
                "iteration": r.iteration,
                "retrieved_chunks": chunks,
                "draft_answer": r.draft_answer,
                "is_supported": r.is_supported,
                "confidence": r.confidence,
                "retrieve_again": r.retrieve_again,
                "new_query": r.new_query,
                "reason": r.reason
            })

        # Assistant message
        output.append({
            "role": "assistant",
            "content": m.final_answer,
            "id": str(m.id) + "_a",
            "reflections": parsed_reflections if parsed_reflections else None
        })

    return output


