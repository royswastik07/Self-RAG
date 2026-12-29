import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router
from core.config import settings
from database.models import Base
from database.session import engine


def _configure_logging() -> None:
    level_name = (settings.LOG_LEVEL or "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    # Keep noisy HTTP client libraries quiet unless explicitly debugging
    for noisy_logger in ("httpx", "httpx2", "httpcore", "httpcore2", "urllib3", "pdfminer"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)


_configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(
        "Starting %s (LLM=%s @ %s | thinking=%s | vision=%s [%s] | pdf_vision=%s | emb_dev=%s | rerank_dev=%s)",
        settings.PROJECT_NAME,
        settings.LLM_MODEL,
        settings.LLM_BASE_URL,
        not settings.LLM_DISABLE_THINKING,
        settings.VISION_ENABLED,
        settings.VISION_LLM_MODEL,
        settings.PDF_VISION_ENABLED,
        settings.EMBEDDING_DEVICE,
        settings.RERANKER_DEVICE,
    )
    # Initialize database tables
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    logger.info("Shutting down %s.", settings.PROJECT_NAME)

app = FastAPI(title="Self-RAG API", lifespan=lifespan)

app.include_router(router, prefix="/api")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict this
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
async def health_check():
    return {"status": "ok"}
