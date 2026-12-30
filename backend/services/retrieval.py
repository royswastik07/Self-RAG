import logging
import time
from typing import Any, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.config import settings
from database.models import ChunkMetadata, Document
from services.embeddings import generate_embedding
from services.hybrid_search import bm25_rank_chunks, reciprocal_rank_fusion
from services.reranker import reranker_service
from services.vector_store import vector_store

logger = logging.getLogger(__name__)


class RetrievalService:
    async def _load_bm25_corpus(
        self,
        db: AsyncSession,
        dataset_id: Optional[int],
    ) -> List[Dict[str, Any]]:
        """Load dataset-scoped chunks from PostgreSQL for lexical BM25 scoring."""
        stmt = (
            select(
                ChunkMetadata.document_id,
                ChunkMetadata.chunk_index,
                ChunkMetadata.text_content,
                Document.file_name,
            )
            .join(Document, ChunkMetadata.document_id == Document.id)
            .order_by(ChunkMetadata.id.desc())
            .limit(max(1, settings.BM25_MAX_CORPUS_CHUNKS))
        )
        if dataset_id is not None:
            stmt = stmt.where(Document.dataset_id == dataset_id)

        result = await db.execute(stmt)
        corpus: List[Dict[str, Any]] = []
        for doc_id, chunk_idx, text_content, file_name in result.all():
            key = f"{doc_id}_{chunk_idx}"
            corpus.append(
                {
                    "key": key,
                    "chunk_index": chunk_idx,
                    "file_name": file_name,
                    "text": text_content or "",
                }
            )
        return corpus

    async def retrieve_and_rerank(
        self,
        query: str,
        dataset_id: Optional[int] = None,
        top_k_retrieval: int = settings.TOP_K_RETRIEVAL,
        top_k_rerank: int = settings.TOP_K_RERANK,
        embedding_models: List[str] = ["BAAI/bge-small-en-v1.5"],
        db: Optional[AsyncSession] = None,
        hybrid_enabled: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Hybrid dense (Qdrant) + lexical (BM25) retrieval fused via RRF, then cross-encoder reranked."""
        t0 = time.perf_counter()
        use_hybrid = (
            settings.HYBRID_SEARCH_ENABLED if hybrid_enabled is None else hybrid_enabled
        ) and db is not None

        candidates_by_key: Dict[str, Dict[str, Any]] = {}
        ranked_lists: List[List[str]] = []
        rrf_weights: List[float] = []
        dense_keys: set[str] = set()

        # 1. Dense retrieval from Qdrant (dataset-filtered) for each embedding model
        for model in embedding_models:
            query_vector = await generate_embedding(query, model_name=model)
            model_points = await vector_store.search(
                query_vector=query_vector,
                limit=top_k_retrieval,
                dataset_id=dataset_id,
                embedding_model=model,
            )

            model_ranked_keys: List[str] = []
            for point in model_points:
                payload = point.payload or {}
                key = f"{payload.get('document_id')}_{payload.get('chunk_index')}"
                model_ranked_keys.append(key)
                dense_keys.add(key)
                if key not in candidates_by_key:
                    candidates_by_key[key] = {
                        "chunk_index": payload.get("chunk_index"),
                        "file_name": payload.get("file_name"),
                        "text": payload.get("text", ""),
                    }
            if model_ranked_keys:
                ranked_lists.append(model_ranked_keys)
                rrf_weights.append(settings.RRF_DENSE_WEIGHT)

        # 2. Lexical BM25 retrieval over dataset chunks in PostgreSQL
        bm25_keys: set[str] = set()
        if use_hybrid and db is not None:
            try:
                corpus = await self._load_bm25_corpus(db, dataset_id)
                bm25_ranked = bm25_rank_chunks(query, corpus, top_k=top_k_retrieval)
                if bm25_ranked:
                    corpus_map = {item["key"]: item for item in corpus}
                    bm25_ranked_keys: List[str] = []
                    for key, _score in bm25_ranked:
                        bm25_ranked_keys.append(key)
                        bm25_keys.add(key)
                        if key not in candidates_by_key and key in corpus_map:
                            entry = corpus_map[key]
                            candidates_by_key[key] = {
                                "chunk_index": entry["chunk_index"],
                                "file_name": entry["file_name"],
                                "text": entry["text"],
                            }
                    ranked_lists.append(bm25_ranked_keys)
                    rrf_weights.append(settings.RRF_BM25_WEIGHT)
            except Exception as exc:
                logger.warning(
                    "[Retrieve] BM25 retrieval failed for dataset=%s; falling back to dense-only: %s",
                    dataset_id,
                    exc,
                )

        if not candidates_by_key:
            logger.info("[Retrieve] dataset=%s | 0 chunks found | query=%r", dataset_id, query[:80])
            return []

        # 3. Fuse rankings with Reciprocal Rank Fusion (RRF)
        if use_hybrid and len(ranked_lists) > 1:
            fused = reciprocal_rank_fusion(
                ranked_lists,
                k=settings.RRF_K,
                weights=rrf_weights,
            )
            fused_keys = [key for key, _ in fused[:top_k_retrieval] if key in candidates_by_key]
        else:
            fused_keys = list(candidates_by_key.keys())[:top_k_retrieval]

        candidate_items = [candidates_by_key[key] for key in fused_keys]
        texts = [item["text"] for item in candidate_items]

        # 4. Cross-encoder rerank
        t_rerank = time.perf_counter()
        reranked_indices_scores = await reranker_service.rerank(query, texts, top_k=top_k_rerank)
        rerank_ms = (time.perf_counter() - t_rerank) * 1000

        # 5. Map back to response format
        final_chunks = []
        for index, score in reranked_indices_scores:
            item = candidate_items[index]
            final_chunks.append(
                {
                    "id": item["chunk_index"],
                    "file_name": item["file_name"],
                    "page_number": None,
                    "section_title": None,
                    "content": item["text"],
                    "confidence_score": float(score),
                }
            )

        overlap = len(dense_keys & bm25_keys)
        top_scores = [f"{c['file_name']}:{c['confidence_score']:.3f}" for c in final_chunks]
        logger.info(
            "[Retrieve] dataset=%s | mode=%s | dense=%d | bm25=%d | overlap=%d | fused=%d | kept=%d | total=%.0fms (rerank=%.0fms) | top=[%s]",
            dataset_id,
            "hybrid-rrf" if use_hybrid else "dense",
            len(dense_keys),
            len(bm25_keys),
            overlap,
            len(candidate_items),
            len(final_chunks),
            (time.perf_counter() - t0) * 1000,
            rerank_ms,
            ", ".join(top_scores),
        )
        return final_chunks


retrieval_service = RetrievalService()
