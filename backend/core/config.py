from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    PROJECT_NAME: str = "Self-RAG API"
    LOG_LEVEL: str = "INFO"  # DEBUG for full reasoning/token traces

    # Postgres
    DATABASE_URL: str = "postgresql+asyncpg://user_v2:password_v2@localhost:5433/self_rag_v2"

    # Qdrant
    QDRANT_URL: str = "http://localhost:6333"

    # OpenAI (kept for optional cloud override / compatibility)
    OPENAI_API_KEY: str = ""
    EMBEDDING_MODEL: str = "text-embedding-3-large"

    # Local embeddings & reranker device placement
    # Keep embeddings on CPU (tiny, fast). Run reranker on GPU in FP16 (~1.5 GB VRAM)
    # to cut rerank latency dramatically while fitting alongside qwen3:4b (3.2 GB) on 6 GB VRAM.
    # Falls back to CPU automatically if CUDA is unavailable (e.g. CPU-only PyTorch).
    EMBEDDING_DEVICE: str = "cpu"
    RERANKER_DEVICE: str = "cuda"
    RERANKER_FP16: bool = True
    RERANKER_BATCH_SIZE: int = 8

    # LLM Provider (OpenAI-compatible: Ollama local, vLLM, Hugging Face TGI, or Groq)
    LLM_BASE_URL: str = "http://localhost:11434/v1"
    LLM_API_KEY: str = "ollama"
    LLM_MODEL: str = "qwen3:4b"
    LLM_TIMEOUT_SECONDS: float = 180.0
    LLM_DISABLE_THINKING: bool = False  # False keeps Qwen3 thinking enabled for chat answers
    REFLECTION_DISABLE_THINKING: bool = True  # Keep reflection JSON fast & avoid 8K-char reasoning loops
    MEMORY_DISABLE_THINKING: bool = True  # Keep turn-3 summary/entity extraction fast & avoid truncation/repeat loops
    STRUCTURED_DISABLE_THINKING_ON_TRUNCATION: bool = True  # Retry without thinking if JSON call overflows max_tokens
    LLM_MAX_TOKENS: int = 3072
    REFLECTION_MAX_TOKENS: int = 2048
    MEMORY_SUMMARY_MAX_TOKENS: int = 500
    MEMORY_ENTITY_MAX_TOKENS: int = 700

    # Vision LLM (used by MarkItDown during document ingestion)
    VISION_ENABLED: bool = True
    VISION_BASE_URL: str = ""  # Empty = fall back to LLM_BASE_URL
    VISION_API_KEY: str = ""   # Empty = fall back to LLM_API_KEY
    VISION_LLM_MODEL: str = "qwen2.5vl:3b"
    VISION_TIMEOUT_SECONDS: float = 120.0
    VISION_MAX_RETRIES: int = 2
    VISION_RETRY_DELAY_SECONDS: float = 1.5

    # Smart PDF figure-page visual extraction (pypdfium2 + pdfplumber -> Vision LLM)
    PDF_VISION_ENABLED: bool = True
    PDF_VISION_MAX_PAGES: int = 12
    PDF_VISION_RENDER_SCALE: float = 1.8
    PDF_VISION_MIN_IMAGE_DIM: int = 100
    PDF_VISION_MAX_TOKENS: int = 800

    # Optional legacy Groq key (kept for easy A/B cloud benchmarking)
    GROQ_API_KEY: str = ""

    # RAG Settings
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    TOP_K_RETRIEVAL: int = 20
    TOP_K_RERANK: int = 5
    HYBRID_SEARCH_ENABLED: bool = True
    RRF_K: int = 60
    RRF_DENSE_WEIGHT: float = 1.0
    RRF_BM25_WEIGHT: float = 1.0
    BM25_MAX_CORPUS_CHUNKS: int = 5000
    MAX_REFLECTION_ITERATIONS: int = 2
    PRE_GEN_REWRITE_ENABLED: bool = True
    PRE_GEN_MIN_RERANK_SCORE: float = 0.05
    LLM_TEMPERATURE: float = 0.0


settings = Settings()
