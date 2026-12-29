import json
from typing import Dict, Any
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, case
from sqlalchemy.orm import selectinload

from database.models import Dataset, Document, ChunkMetadata, Session, ChatHistory, ReflectionLog

MAX_TRACE_QUERY_ROWS = 200
MAX_TRACES = 50
MAX_REWRITES = 15


def _safe_json_loads(raw: str | None, default: Any) -> Any:
    """Parse JSON safely, returning default when empty or malformed."""
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return default


async def get_observability_data(db: AsyncSession) -> Dict[str, Any]:
    """Calculate production RAG telemetry, confidence metrics, and query execution traces."""
    # 1. System Counters
    total_datasets = (await db.scalar(select(func.count()).select_from(Dataset))) or 0
    total_documents = (await db.scalar(select(func.count()).select_from(Document))) or 0
    total_chunks = (await db.scalar(select(func.count()).select_from(ChunkMetadata))) or 0

    # 2. Global and per-dataset SQL aggregates (avoid loading full chat history into memory)
    latest_ref_subq = (
        select(
            ReflectionLog.chat_id.label("chat_id"),
            ReflectionLog.is_supported.label("is_supported"),
            ReflectionLog.confidence.label("confidence"),
            func.row_number()
            .over(
                partition_by=ReflectionLog.chat_id,
                order_by=(ReflectionLog.iteration.desc(), ReflectionLog.id.desc()),
            )
            .label("rn"),
        )
        .subquery()
    )

    ref_agg_subq = (
        select(
            ReflectionLog.chat_id.label("chat_id"),
            func.count(ReflectionLog.id).label("ref_count"),
            func.max(case((ReflectionLog.retrieve_again.is_(True), 1), else_=0)).label("any_retrieve_again"),
        )
        .group_by(ReflectionLog.chat_id)
        .subquery()
    )

    per_chat_subq = (
        select(
            ChatHistory.id.label("chat_id"),
            Session.dataset_id.label("dataset_id"),
            case((latest_ref_subq.c.is_supported.is_(True), 1), else_=0).label("is_supported"),
            func.coalesce(latest_ref_subq.c.confidence, 0.0).label("confidence"),
            case(
                (
                    (func.coalesce(ref_agg_subq.c.ref_count, 0) > 1)
                    | (func.coalesce(ref_agg_subq.c.any_retrieve_again, 0) == 1),
                    1,
                ),
                else_=0,
            ).label("did_loop"),
        )
        .outerjoin(Session, ChatHistory.session_id == Session.id)
        .outerjoin(
            latest_ref_subq,
            (latest_ref_subq.c.chat_id == ChatHistory.id) & (latest_ref_subq.c.rn == 1),
        )
        .outerjoin(ref_agg_subq, ref_agg_subq.c.chat_id == ChatHistory.id)
        .subquery()
    )

    kpi_row = (
        await db.execute(
            select(
                func.count(per_chat_subq.c.chat_id),
                func.coalesce(func.sum(per_chat_subq.c.is_supported), 0),
                func.coalesce(func.sum(per_chat_subq.c.confidence), 0.0),
                func.coalesce(func.sum(per_chat_subq.c.did_loop), 0),
            )
        )
    ).one()

    total_queries = int(kpi_row[0] or 0)
    supported_count = int(kpi_row[1] or 0)
    total_confidence = float(kpi_row[2] or 0.0)
    loop_count = int(kpi_row[3] or 0)
    first_pass_success_count = max(0, total_queries - loop_count)

    # Fetch dataset metadata and document counts
    dataset_res = await db.execute(select(Dataset))
    datasets = dataset_res.scalars().all()
    dataset_map = {d.id: d.name for d in datasets}

    doc_count_res = await db.execute(
        select(Document.dataset_id, func.count(Document.id)).group_by(Document.dataset_id)
    )
    doc_counts = dict(doc_count_res.all())

    ds_agg_res = await db.execute(
        select(
            per_chat_subq.c.dataset_id,
            func.count(per_chat_subq.c.chat_id),
            func.coalesce(func.sum(per_chat_subq.c.is_supported), 0),
            func.coalesce(func.sum(per_chat_subq.c.confidence), 0.0),
            func.coalesce(func.sum(per_chat_subq.c.did_loop), 0),
        )
        .where(per_chat_subq.c.dataset_id.is_not(None))
        .group_by(per_chat_subq.c.dataset_id)
    )
    ds_agg_map = {row[0]: row for row in ds_agg_res.all()}

    dataset_statistics = []
    for d_id, d_name in dataset_map.items():
        agg = ds_agg_map.get(d_id)
        t_q = int(agg[1] or 0) if agg else 0
        sup_q = int(agg[2] or 0) if agg else 0
        conf_sum = float(agg[3] or 0.0) if agg else 0.0
        ds_loops = int(agg[4] or 0) if agg else 0
        first_pass_q = max(0, t_q - ds_loops)

        ds_mean_conf = (conf_sum / t_q) if t_q > 0 else 0.0
        ds_first_pass = (first_pass_q / t_q) if t_q > 0 else 0.0

        dataset_statistics.append({
            "dataset_id": d_id,
            "dataset_name": d_name,
            "document_count": doc_counts.get(d_id, 0),
            "total_queries": t_q,
            "supported_queries": sup_q,
            "meanConfidence": round(ds_mean_conf * 100, 1),
            "firstPassRate": round(ds_first_pass * 100, 1),
        })

    # 3. Fetch only bounded recent ChatHistory records for traces and query rewrites
    query = (
        select(ChatHistory)
        .options(
            selectinload(ChatHistory.reflections),
            selectinload(ChatHistory.session),
        )
        .order_by(ChatHistory.created_at.desc())
        .limit(MAX_TRACE_QUERY_ROWS)
    )
    result = await db.execute(query)
    chat_records = result.scalars().all()

    query_rewrites = []
    traces = []

    for chat in chat_records:
        reflections = sorted(chat.reflections or [], key=lambda r: (r.iteration or 0, r.id or 0))
        last_ref = reflections[-1] if reflections else None

        is_sup = last_ref.is_supported if last_ref else False
        conf = last_ref.confidence if last_ref else 0.0

        if len(query_rewrites) < MAX_REWRITES:
            for r in reflections:
                if r.new_query:
                    query_rewrites.append({
                        "original_query": chat.user_query,
                        "rewritten_query": r.new_query,
                        "reason": r.reason,
                        "iteration": r.iteration,
                        "created_at": chat.created_at.isoformat() if chat.created_at else None,
                    })
                    if len(query_rewrites) >= MAX_REWRITES:
                        break

        if len(traces) < MAX_TRACES:
            sess = chat.session
            ds_id = sess.dataset_id if sess else None
            parsed_reflections = []
            for r in reflections:
                chunks = _safe_json_loads(r.retrieved_chunks, [])
                parsed_reflections.append({
                    "iteration": r.iteration,
                    "retrieved_chunks": chunks if isinstance(chunks, list) else [],
                    "draft_answer": r.draft_answer,
                    "is_supported": r.is_supported,
                    "confidence": r.confidence,
                    "retrieve_again": r.retrieve_again,
                    "new_query": r.new_query,
                    "reason": r.reason,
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
                "created_at": chat.created_at.isoformat() if chat.created_at else None,
            })

    # --- Global Metric Formulas ---
    mean_confidence = (total_confidence / total_queries) if total_queries > 0 else 0.0
    first_pass_rate = (first_pass_success_count / total_queries) if total_queries > 0 else 0.0
    grounded_rate = (supported_count / total_queries) if total_queries > 0 else 0.0
    loop_rate = (loop_count / total_queries) if total_queries > 0 else 0.0

    # --- Fetch Active Sessions for Memory Inspector ---
    sess_res = await db.execute(
        select(Session)
        .order_by(Session.updated_at.desc())
        .limit(10)
    )
    active_sessions = []
    for s in sess_res.scalars().all():
        entities = _safe_json_loads(s.entity_register, {})
        active_sessions.append({
            "id": s.id,
            "dataset_name": dataset_map.get(s.dataset_id, "Unknown"),
            "title": s.title or "Untitled Session",
            "turn_count": s.turn_count or 0,
            "rolling_summary": s.rolling_summary or "No summary generated yet.",
            "entity_register": entities if isinstance(entities, dict) else {},
            "updated_at": s.updated_at.isoformat() if s.updated_at else None,
        })

    return {
        "kpis": {
            "totalDatasets": total_datasets,
            "totalDocuments": total_documents,
            "totalChunks": total_chunks,
            "totalQueries": total_queries,
            "meanConfidence": round(mean_confidence * 100, 1),
            "firstPassRate": round(first_pass_rate * 100, 1),
            "groundedRate": round(grounded_rate * 100, 1),
            "reflectionLoopRate": round(loop_rate * 100, 1),
        },
        "datasetStats": dataset_statistics,
        "queryRewrites": query_rewrites,
        "traces": traces,
        "memorySessions": active_sessions,
    }
