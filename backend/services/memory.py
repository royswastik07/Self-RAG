import json
import logging
import uuid
from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.config import settings
from database.models import ChatHistory, Session
from services.llm_client import chat_completion, extract_json_object

logger = logging.getLogger(__name__)

SUMMARIZE_EVERY_N_TURNS = 3
MAX_MEMORY_ANSWER_CHARS = 800  # Prevent huge multi-page essays from bloating summary/entity prompts


async def create_session(dataset_id: int, db: AsyncSession, title: str = "New Conversation") -> Session:
    """Create a new chat session for a dataset."""
    session = Session(
        id=str(uuid.uuid4()),
        dataset_id=dataset_id,
        title=title,
        rolling_summary=None,
        entity_register="{}",
        turn_count=0,
    )
    db.add(session)
    await db.commit()
    await db.refresh(session)
    return session


async def get_or_create_session(dataset_id: int, db: AsyncSession, session_id: Optional[str] = None) -> Session:
    """Get an existing session by ID, or get the most recent session for dataset, or create a new one."""
    if session_id:
        result = await db.execute(
            select(Session).where(
                Session.id == session_id,
                Session.dataset_id == dataset_id,
            )
        )
        session = result.scalar_one_or_none()
        if session:
            return session

    # Get most recent session for dataset
    result = await db.execute(
        select(Session)
        .where(Session.dataset_id == dataset_id)
        .order_by(Session.updated_at.desc())
    )
    session = result.scalars().first()
    if not session:
        session = await create_session(dataset_id, db)
    return session


async def get_sessions_for_dataset(dataset_id: int, db: AsyncSession):
    """List all sessions for a dataset, ordered by most recently updated."""
    result = await db.execute(
        select(Session)
        .where(Session.dataset_id == dataset_id)
        .order_by(Session.updated_at.desc())
    )
    return result.scalars().all()


async def delete_session(session_id: str, db: AsyncSession) -> bool:
    """Delete a chat session and all its messages."""
    result = await db.execute(
        select(Session).where(Session.id == session_id)
    )
    session = result.scalar_one_or_none()
    if not session:
        return False
    await db.delete(session)
    await db.commit()
    return True


async def rename_session(session_id: str, new_title: str, db: AsyncSession) -> Optional[Session]:
    """Rename a chat session."""
    result = await db.execute(
        select(Session).where(Session.id == session_id)
    )
    session = result.scalar_one_or_none()
    if not session:
        return None
    session.title = new_title.strip()
    await db.commit()
    await db.refresh(session)
    return session


async def load_memory_context(session: Session, db: AsyncSession) -> str:
    """Load and format the memory context to inject into the LLM prompt."""
    result = await db.execute(
        select(ChatHistory)
        .where(ChatHistory.session_id == session.id)
        .order_by(ChatHistory.created_at.desc())
        .limit(SUMMARIZE_EVERY_N_TURNS)
    )
    recent_messages = list(reversed(result.scalars().all()))

    if not session.rolling_summary and not recent_messages:
        return ""

    try:
        entities = json.loads(session.entity_register or "{}")
        if not isinstance(entities, dict):
            entities = {}
    except (json.JSONDecodeError, TypeError):
        logger.warning("Corrupt entity_register for session %s; ignoring.", session.id)
        entities = {}

    parts = ["=== CONVERSATION MEMORY ==="]

    if entities:
        parts.append(f"KEY ENTITIES: {json.dumps(entities, indent=2)}")

    if session.rolling_summary:
        parts.append(f"CONVERSATION SUMMARY: {session.rolling_summary}")

    if recent_messages:
        parts.append("RECENT EXCHANGES:")
        for msg in recent_messages:
            parts.append(f"  User: {msg.user_query}")
            parts.append(f"  AI: {msg.final_answer}")

    parts.append("===========================")
    return "\n".join(parts)


async def save_message(session: Session, user_query: str, final_answer: str, db: AsyncSession) -> ChatHistory:
    """Persist a message pair to the database and update session title if default."""
    if session.title == "New Conversation" and user_query:
        clean_title = user_query.strip()
        if len(clean_title) > 40:
            clean_title = clean_title[:40] + "..."
        session.title = clean_title

    chat = ChatHistory(
        session_id=session.id,
        user_query=user_query,
        final_answer=final_answer,
    )
    db.add(chat)
    await db.commit()
    await db.refresh(chat)
    return chat


async def update_memory(session: Session, db: AsyncSession):
    """Increment turn count and trigger summarization every N turns."""
    # Capture scalar ID before commit/rollback so async error logging never triggers MissingGreenlet.
    session_id = session.id
    session.turn_count = (session.turn_count or 0) + 1
    await db.commit()

    if session.turn_count % SUMMARIZE_EVERY_N_TURNS == 0:
        logger.info(
            "[Memory] Triggering rolling summary update for session=%s (turn=%d).",
            session_id,
            session.turn_count,
        )
        try:
            await _run_summarizer(session, db)
        except Exception:
            await db.rollback()
            logger.exception("Failed to update conversation memory for session %s", session_id)
    else:
        logger.debug(
            "[Memory] Session=%s turn=%d (next summary at turn %d).",
            session_id,
            session.turn_count,
            ((session.turn_count // SUMMARIZE_EVERY_N_TURNS) + 1) * SUMMARIZE_EVERY_N_TURNS,
        )


async def _run_summarizer(session: Session, db: AsyncSession):
    """Run the LLM summarizer + entity extractor to compress conversation memory."""
    session_id = session.id
    result = await db.execute(
        select(ChatHistory)
        .where(ChatHistory.session_id == session_id)
        .order_by(ChatHistory.created_at.desc())
        .limit(SUMMARIZE_EVERY_N_TURNS)
    )
    recent_messages = list(reversed(result.scalars().all()))
    if not recent_messages:
        return

    raw_exchanges = "\n".join([
        f"User: {m.user_query}\nAI: {(m.final_answer or '')[:MAX_MEMORY_ANSWER_CHARS]}"
        + ("..." if len(m.final_answer or "") > MAX_MEMORY_ANSWER_CHARS else "")
        for m in recent_messages
    ])
    current_summary = session.rolling_summary or "None yet."
    current_entities = session.entity_register or "{}"

    # --- Summary LLM call ---
    summary_prompt = f"""You are a memory compressor for a document Q&A assistant.

Given the existing summary and new conversation exchanges, produce an UPDATED summary that:
- Retains ALL important facts, topics, and the user's research focus
- Preserves named entities (people, companies, numbers, dates, decisions)
- Drops pleasantries, filler phrases, and repeated information
- Is concise — maximum 200 words

Current summary: {current_summary}

New exchanges:
{raw_exchanges}

Updated summary (200 words max):"""

    new_summary = await chat_completion(
        messages=[{"role": "user", "content": summary_prompt}],
        model=settings.LLM_MODEL,
        temperature=0.0,
        max_tokens=settings.MEMORY_SUMMARY_MAX_TOKENS,
        disable_thinking=settings.MEMORY_DISABLE_THINKING,
    )
    if not new_summary.strip():
        logger.warning(
            "Empty rolling summary returned for session %s; keeping previous summary.",
            session_id,
        )
        new_summary = session.rolling_summary

    # --- Entity LLM call ---
    entity_prompt = f"""Extract and update key entities from this conversation exchange as a JSON object.
Merge with the existing entity map (new values override old ones for same key).

Rules:
- Keys = entity names (people, organizations, metrics, concepts, decisions)
- Values = factual description of what was established about them
- Only include specific, factual information — skip vague or conversational content
- Return ONLY valid JSON, no explanation

Existing entities: {current_entities}

New exchange:
{raw_exchanges}

Updated JSON:"""

    raw_entities = await chat_completion(
        messages=[
            {"role": "system", "content": "Return ONLY a valid JSON object mapping entity names to factual descriptions."},
            {"role": "user", "content": entity_prompt},
        ],
        model=settings.LLM_MODEL,
        temperature=0.0,
        max_tokens=settings.MEMORY_ENTITY_MAX_TOKENS,
        response_format={"type": "json_object"},
        disable_thinking=settings.MEMORY_DISABLE_THINKING,
    )

    try:
        parsed_entities = extract_json_object(raw_entities)
        # Ensure clean JSON-serializable dict with string keys
        normalized = {str(k): v for k, v in parsed_entities.items()}
        new_entities = json.dumps(normalized)
    except ValueError as exc:
        logger.warning(
            "Entity extraction JSON parse failed for session %s; keeping previous entities. Error: %s",
            session_id,
            exc,
        )
        new_entities = current_entities

    # Persist updated memory
    session.rolling_summary = new_summary
    session.entity_register = new_entities
    await db.commit()
    try:
        entity_count = len(json.loads(new_entities))
    except Exception:
        entity_count = -1
    logger.info(
        "[Memory] Updated session=%s | summary=%dch | entities=%d",
        session_id,
        len(new_summary or ""),
        entity_count,
    )
