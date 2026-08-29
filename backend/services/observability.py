import json
from typing import Dict, Any, List
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from sqlalchemy.orm import selectinload

from database.models import Dataset, Document, ChunkMetadata, Session, ChatHistory, ReflectionLog

async def get_observability_data(db: AsyncSession) -> Dict[str, Any]:
    """Calculate production RAG telemetry, Precision, Recall, F1, and Query Execution Traces."""
    
    # 1. System Counters
    total_datasets = (await db.scalar(select(func.count()).select_from(Dataset))) or 0
    total_documents = (await db.scalar(select(func.count()).select_from(Document))) or 0
    total_chunks = (await db.scalar(select(func.count()).select_from(ChunkMetadata))) or 0
    total_sessions = (await db.scalar(select(func.count()).select_from(Session))) or 0

    # 2. Fetch all ChatHistory with reflections and sessions
    query = (
        select(ChatHistory)
        .options(
            selectinload(ChatHistory.reflections),
            selectinload(ChatHistory.session).selectinload(Session.messages)
        )
        .order_by(ChatHistory.created_at.desc())
    )
    result = await db.execute(query)
    chat_records = result.scalars().all()

    total_queries = len(chat_records)

    # Fetch dataset map {dataset_id: dataset_name}
    dataset_res = await db.execute(select(Dataset))
    datasets = dataset_res.scalars().all()
    dataset_map = {d.id: d.name for d in datasets}

    # Fetch document count per dataset
    doc_count_res = await db.execute(
        select(Document.dataset_id, func.count(Document.id)).group_by(Document.dataset_id)
    )
    doc_counts = dict(doc_count_res.all())

    # Metric tracking variables
    supported_count = 0
    total_confidence = 0.0
    loop_count = 0
    first_pass_success_count = 0
    
    query_rewrites = []
    dataset_stats_map: Dict[int, Dict[str, Any]] = {}

    for d_id, d_name in dataset_map.items():
        dataset_stats_map[d_id] = {
            "dataset_id": d_id,
            "dataset_name": d_name,
            "document_count": doc_counts.get(d_id, 0),
            "total_queries": 0,
            "supported_queries": 0,
            "confidence_sum": 0.0,
            "first_pass_count": 0,
        }

    traces = []

    for chat in chat_records:
        reflections = chat.reflections or []
        last_ref = reflections[-1] if reflections else None
        
        is_sup = last_ref.is_supported if last_ref else False
        conf = last_ref.confidence if last_ref else 0.0
        did_loop = len(reflections) > 1 or any(r.retrieve_again for r in reflections)

        if is_sup:
            supported_count += 1
        total_confidence += conf

        if did_loop:
            loop_count += 1
        else:
            first_pass_success_count += 1

        # Track query rewrites
        for r in reflections:
            if r.new_query:
                query_rewrites.append({
                    "original_query": chat.user_query,
                    "rewritten_query": r.new_query,
                    "reason": r.reason,
                    "iteration": r.iteration,
                    "created_at": chat.created_at.isoformat() if chat.created_at else None
                })

        # Dataset stats tracking
        sess = chat.session
        ds_id = sess.dataset_id if sess else None
        if ds_id and ds_id in dataset_stats_map:
            dataset_stats_map[ds_id]["total_queries"] += 1
            if is_sup:
                dataset_stats_map[ds_id]["supported_queries"] += 1
            dataset_stats_map[ds_id]["confidence_sum"] += conf
            if not did_loop:
                dataset_stats_map[ds_id]["first_pass_count"] += 1

        # Format Trace item
        parsed_reflections = []
        for r in reflections:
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

        traces.append({
            "id": chat.id,
            "session_id": chat.session_id,
            "session_title": sess.title if sess else "Untitled",
            "dataset_name": dataset_map.get(ds_id, "Unknown") if ds_id else "Unknown",
            "user_query": chat.user_query,
            "final_answer": chat.final_answer,
            "is_supported": is_sup,
            "confidence": conf,
            "iterations": len(reflections),
            "reflections": parsed_reflections,
            "created_at": chat.created_at.isoformat() if chat.created_at else None
        })

    # --- Metrics Formulas ---
    # Precision = Average confidence of evaluation across queries
    precision = (total_confidence / total_queries) if total_queries > 0 else 0.0
    
    # Recall = Rate of queries resolved in 1st pass without needing re-retrieval
    recall = (first_pass_success_count / total_queries) if total_queries > 0 else 0.0
    
    # F1 Score = 2 * (P * R) / (P + R)
    if (precision + recall) > 0:
        f1_score = 2 * (precision * recall) / (precision + recall)
    else:
        f1_score = 0.0

    grounded_rate = (supported_count / total_queries) if total_queries > 0 else 0.0
    loop_rate = (loop_count / total_queries) if total_queries > 0 else 0.0

    # Format per-dataset stats list
    dataset_statistics = []
    for d_id, ds in dataset_stats_map.items():
        t_q = ds["total_queries"]
        ds_prec = (ds["confidence_sum"] / t_q) if t_q > 0 else 0.0
        ds_rec = (ds["first_pass_count"] / t_q) if t_q > 0 else 0.0
        ds_f1 = (2 * ds_prec * ds_rec / (ds_prec + ds_rec)) if (ds_prec + ds_rec) > 0 else 0.0
        
        dataset_statistics.append({
            "dataset_id": d_id,
            "dataset_name": ds["dataset_name"],
            "document_count": ds["document_count"],
            "total_queries": t_q,
            "supported_queries": ds["supported_queries"],
            "precision": round(ds_prec * 100, 1),
            "recall": round(ds_rec * 100, 1),
            "f1_score": round(ds_f1 * 100, 1),
        })

    # --- Fetch Active Sessions for Memory Inspector ---
    sess_res = await db.execute(
        select(Session)
        .order_by(Session.updated_at.desc())
        .limit(10)
    )
    active_sessions = []
    for s in sess_res.scalars().all():
        active_sessions.append({
            "id": s.id,
            "dataset_name": dataset_map.get(s.dataset_id, "Unknown"),
            "title": s.title or "Untitled Session",
            "turn_count": s.turn_count or 0,
            "rolling_summary": s.rolling_summary or "No summary generated yet.",
            "entity_register": json.loads(s.entity_register or "{}"),
            "updated_at": s.updated_at.isoformat() if s.updated_at else None
        })

    return {
        "kpis": {
            "totalDatasets": total_datasets,
            "totalDocuments": total_documents,
            "totalChunks": total_chunks,
            "totalQueries": total_queries,
            "precision": round(precision * 100, 1),
            "recall": round(recall * 100, 1),
            "f1Score": round(f1_score * 100, 1),
            "groundedRate": round(grounded_rate * 100, 1),
            "reflectionLoopRate": round(loop_rate * 100, 1),
        },
        "datasetStats": dataset_statistics,
        "queryRewrites": query_rewrites[:15],
        "traces": traces[:50],
        "memorySessions": active_sessions
    }
