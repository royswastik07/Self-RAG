import asyncio
import logging
import threading
from typing import List, Tuple

import torch
import transformers
from sentence_transformers import CrossEncoder

from core.config import settings

logger = logging.getLogger(__name__)


def _resolve_reranker_device(requested: str) -> str:
    """Resolve requested reranker device with safe CPU fallback when CUDA is unavailable."""
    target = (requested or "cpu").strip().lower()
    if target == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if target.startswith("cuda") and not torch.cuda.is_available():
        logger.warning(
            "[Reranker] Requested device '%s' is unavailable (CUDA not detected); falling back to 'cpu'.",
            requested,
        )
        return "cpu"
    return target


def _build_model_kwargs(device: str) -> dict:
    """Use FP16 on CUDA when enabled to cut bge-reranker-large VRAM from ~2.6 GB to ~1.5 GB."""
    if not (device.startswith("cuda") and settings.RERANKER_FP16):
        return {}
    # transformers 5.x prefers 'dtype'; transformers 4.x uses 'torch_dtype'.
    major_version = int(transformers.__version__.split(".", 1)[0])
    dtype_key = "dtype" if major_version >= 5 else "torch_dtype"
    return {dtype_key: torch.float16}


class RerankerService:
    def __init__(self):
        self.device = _resolve_reranker_device(settings.RERANKER_DEVICE)
        model_kwargs = _build_model_kwargs(self.device)
        self._lock = threading.Lock()
        self.model = CrossEncoder(
            "BAAI/bge-reranker-large",
            device=self.device,
            model_kwargs=model_kwargs or None,
        )
        dtype_label = "float16" if model_kwargs else "float32"
        logger.info(
            "[Reranker] Loaded BAAI/bge-reranker-large on device=%s | dtype=%s | batch_size=%d",
            self.device,
            dtype_label,
            settings.RERANKER_BATCH_SIZE,
        )

    def _rerank_sync(self, query: str, texts: List[str], top_k: int) -> List[Tuple[int, float]]:
        """Run the reranking model and return (index_in_texts, score) sorted descending."""
        if not texts:
            return []

        pairs = [[query, text] for text in texts]
        with self._lock:
            scores = self.model.predict(
                pairs,
                batch_size=settings.RERANKER_BATCH_SIZE,
                show_progress_bar=False,
            )

        scored_indices = list(enumerate(scores))
        scored_indices.sort(key=lambda x: x[1], reverse=True)
        return scored_indices[:top_k]

    async def rerank(self, query: str, texts: List[str], top_k: int = settings.TOP_K_RERANK) -> List[Tuple[int, float]]:
        """Asynchronously calls the synchronous reranker model."""
        return await asyncio.to_thread(self._rerank_sync, query, texts, top_k)


reranker_service = RerankerService()
