# Local Hugging Face + Ollama Migration — Design & Implementation Plan

> **Branch:** `feature/local-ollama-hf` (branched from `main` at `ee216ab`)  
> **Status:** Implemented & verified end-to-end on WSL2 Ubuntu 24.04 + Windows hybrid dev setup  
> **Target Hardware:** Laptop GPU — NVIDIA GeForce RTX 3050 (6 GB VRAM), Windows + WSL2 Ubuntu 24.04

---

## 1. Goal

Remove the hard dependency on the Groq API and run **Hugging Face open-weights models locally on the laptop GPU** across the entire Self-RAG pipeline:

- Answer generation (`generation.py`)
- Self-RAG reflection & query rewriting (`reflection.py`)
- Rolling conversation summary & entity extraction (`memory.py`)
- Image & embedded-visual description during document ingestion (`ingestion.py`)

At the same time, keep the backend **provider-agnostic** via the OpenAI-compatible HTTP contract (`/v1/chat/completions`), so swapping between **Ollama (local)**, **vLLM / Hugging Face TGI (prod)**, or **Groq (cloud benchmark)** requires only `.env` changes — zero code edits.

---

## 2. Target Architecture

```mermaid
flowchart LR
    subgraph Client["Frontend (React)"]
        UI["Chat / Upload / Observability UI"]
    end

    subgraph API["Backend (FastAPI - backend/)"]
        Routes["api/routes.py"]
        Gen["services/generation.py"]
        Ref["services/reflection.py"]
        Mem["services/memory.py"]
        Ing["services/ingestion.py (MarkItDown)"]
        Ret["services/retrieval.py"]
        LLMC["services/llm_client.py (NEW)<br/>OpenAI-compatible + JSON guard"]
        Emb["services/embeddings.py<br/>bge-small-en-v1.5"]
        Rer["services/reranker.py<br/>bge-reranker-large"]
    end

    subgraph Data["Docker Databases"]
        PG[("PostgreSQL :5433")]
        QD[("Qdrant :6333")]
    end

    subgraph Serving["Decoupled Inference Server"]
        OL["Ollama :11434/v1<br/>(GPU, max 1 loaded model)"]
        M1["Text model: qwen3:4b / qwen2.5:3b"]
        M2["Vision model: qwen2.5vl:3b"]
        OL --- M1
        OL --- M2
    end

    UI --> Routes
    Routes --> Ret
    Routes --> Gen
    Routes --> Ref
    Routes --> Mem
    Routes --> Ing
    Ret --> Emb
    Ret --> Rer
    Ret --> QD
    Routes --> PG
    Gen --> LLMC
    Ref --> LLMC
    Mem --> LLMC
    Ing --> LLMC
    LLMC -->|"HTTP /v1/chat/completions"| OL
```

### Why this architecture (and why it interviews well)

1. **Decoupled inference from the API server** — Just like Postgres and Qdrant live outside FastAPI, model weights never live inside Python API workers. `uvicorn --reload` stays instant, and API workers scale independently from GPU memory.
2. **Provider-agnostic adapter pattern** — One shared OpenAI-compatible client (`backend/services/llm_client.py`). The `openai` SDK is **already installed** in `backend/pyproject.toml`. Local dev hits `http://localhost:11434/v1`; production can switch to **vLLM**, **Hugging Face TGI / Inference Endpoints**, or **Groq** with one `.env` change.
3. **Hardware-aware serving** — Explicitly manages the 6 GB VRAM budget with single-model residency (`OLLAMA_MAX_LOADED_MODELS=1`), quantized GGUF weights, and keeping embeddings/reranker off the GPU by default.
4. **Resilient structured outputs** — Combines Ollama `json_schema` / `json_object` constrained decoding with defensive JSON parsing (`<think>` stripping, fence stripping, Pydantic validation, explicit error logging, safe fallback).

---

## 3. Hardware Check & 6 GB VRAM Budget

Observed on this laptop (Windows):

- **GPU:** `NVIDIA GeForce RTX 3050` — **6 GB VRAM (`6144 MiB`)**
- **Backend Python venv (`backend/.venv`):** `torch 2.13.0+cpu` (`cuda: False`).
- **WSL2 conda env (`self-rag`):** `torch 2.16.0` (CUDA wheel installed on Linux). `EMBEDDING_DEVICE="cpu"` keeps embeddings off VRAM; `RERANKER_DEVICE="cuda"` runs `BAAI/bge-reranker-large` on GPU in **FP16** (`~1.5 GB VRAM`, `batch_size=8`) to cut rerank latency from `13.4s` down to sub-second while fitting alongside `qwen3:4b` (`3.2 GB`) inside 6 GB VRAM. Automatically falls back to `cpu` when CUDA is unavailable (e.g. Windows `torch+cpu`).
- **Ollama:** Installing in WSL2 Ubuntu 24.04 (do not run a second Ollama instance on Windows to avoid port `11434` conflicts and duplicate weights).

### Memory budget

| Component | Where it runs | Approx. memory | Notes |
| --- | --- | --- | --- |
| `BAAI/bge-small-en-v1.5` (embeddings) | CPU (SentenceTransformers) | ~130 MB RAM | Fast on CPU; no VRAM cost |
| `BAAI/bge-reranker-large` (reranker) | GPU (FP16, `batch_size=8`) | ~1.5 GB VRAM | Cuts rerank latency dramatically while coexisting with `qwen3:4b` (`3.2 GB`); auto-falls back to CPU if CUDA unavailable. Set `RERANKER_DEVICE=cpu` in `.env` if tight during heavy vision ingestion |
| `qwen3:4b` (default Q4 text model) | GPU (Ollama) | ~2.5–3.2 GB VRAM (with KV cache) | Fits cleanly with ~8K context on 6 GB |
| `qwen2.5:3b` (lighter text alternative) | GPU (Ollama) | ~1.9–2.5 GB VRAM | Non-thinking, slightly faster |
| `qwen2.5vl:3b` (vision model) | GPU (Ollama) | ~3.2–4.0 GB VRAM | Loaded only during image/visual ingestion |

> **Important:** Because `qwen3:4b` + `qwen2.5vl:3b` together exceed 6 GB VRAM, configure **`OLLAMA_MAX_LOADED_MODELS=1`** so Ollama automatically unloads one before loading the other. Ingestion and chat will swap cleanly instead of spilling to CPU RAM or throwing OOM errors.

---

## 4. Recommended Models (Hugging Face / Ollama)

| Role | Primary Recommendation | Alternative | Size (approx.) | Notes |
| --- | --- | --- | --- | --- |
| **Chat / Reflection / Memory** | `qwen3:4b` (**thinking enabled**) | `qwen2.5:3b` | ~2.5 GB / ~1.9 GB | `LLM_DISABLE_THINKING=False` by default. `llm_client.py` strips `<think>...</think>` before returning answers/summaries or parsing JSON, and uses larger `max_tokens` budgets (`1500`–`2048`) so reasoning never truncates output. |
| **Vision (`MarkItDown`)** | `qwen2.5vl:3b` | `gemma3:4b` | ~3.2 GB / ~3.3 GB | Requires **Ollama >= 0.7.0**. Good at charts, tables, screenshots, and embedded PDF figures. |
| **Direct HF Hub GGUF (optional)** | `ollama pull hf.co/<org>/<repo>` | — | Varies | Any Q4_K_M GGUF on Hugging Face Hub works directly in Ollama if you want an exact HF repo tag. |

> **Quality expectation:** Moving from Groq's `openai/gpt-oss-120b` to a local 3B–4B model trades some reasoning depth for zero API cost, privacy, and local control. Measure the exact delta on the existing **Observability** page (Section 8).

---

## 5. Prerequisites & Setup (Windows + Linux)

### 5.1 Verify NVIDIA driver (both OSes)

```bash
nvidia-smi
```

Confirm your RTX 3050 appears with `6144MiB` total memory and an up-to-date CUDA driver.

---

### 5.2 Install Ollama

#### Linux (recommended for native GPU perf)

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

If using a systemd service, check status:

```bash
systemctl status ollama
```

Optional: add your user to `video` / `render` groups if your distro restricts `/dev/nvidia*` or GPU monitoring (usually unnecessary with proprietary NVIDIA drivers).

Ensure Docker (for Postgres + Qdrant) also works on Linux:

```bash
docker compose up -d
```

#### Windows

Download and install Ollama from https://ollama.com/download/windows (or via `winget`):

```powershell
winget install Ollama.Ollama
```

After install, restart your terminal and verify:

```powershell
ollama --version
```

*(Ensure version is **>= 0.7.0** for `qwen2.5vl:3b`.)*

---

### 5.3 Configure Ollama environment variables for 6 GB VRAM

Set these so Ollama uses the GPU cleanly and never keeps both text and vision models pinned in VRAM simultaneously:

| Variable | Recommended Value | Why |
| --- | --- | --- |
| `OLLAMA_MAX_LOADED_MODELS` | `1` | Guarantees text & vision models swap cleanly inside 6 GB VRAM |
| `OLLAMA_NUM_PARALLEL` | `1` | Prevents multiple KV caches from blowing past 6 GB |
| `OLLAMA_FLASH_ATTENTION` | `1` | Cuts KV-cache memory & speeds up longer RAG prompts |
| `OLLAMA_KEEP_ALIVE` | `5m` | Keeps active model warm during chat, frees VRAM when idle |
| `OLLAMA_HOST` | `127.0.0.1:11434` | Local-only access (change to `0.0.0.0:11434` only if backend runs inside Docker) |

**Linux (systemd override):**

```bash
sudo systemctl edit ollama
```

Add:

```ini
[Service]
Environment="OLLAMA_MAX_LOADED_MODELS=1"
Environment="OLLAMA_NUM_PARALLEL=1"
Environment="OLLAMA_FLASH_ATTENTION=1"
Environment="OLLAMA_KEEP_ALIVE=5m"
```

Then reload and restart:

```bash
sudo systemctl daemon-reload
sudo systemctl restart ollama
```

**Windows (PowerShell, persistent user env vars):**

```powershell
[Environment]::SetEnvironmentVariable("OLLAMA_MAX_LOADED_MODELS", "1", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_NUM_PARALLEL", "1", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_FLASH_ATTENTION", "1", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_KEEP_ALIVE", "5m", "User")
```

Restart the Ollama tray app after setting these.

---

### 5.4 Pull models & verify GPU offload

```bash
ollama pull qwen3:4b
ollama pull qwen2.5vl:3b
```

Verify both models are installed:

```bash
ollama list
```

Run a quick prompt and verify **100% GPU offload** (not CPU fallback):

```bash
ollama run qwen3:4b "Reply with just: OK"
ollama ps
```

In `ollama ps`, check the **`PROCESSOR`** column — you want **`100% GPU`** (or high GPU %, e.g. `>85% GPU` if context is large). Also check `nvidia-smi` shows `ollama` using VRAM.

---

### 5.5 Optional smoke test against the OpenAI-compatible API

**Chat (with thinking disabled for `qwen3:4b`):**

```bash
curl http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3:4b",
    "temperature": 0,
    "reasoning_effort": "none",
    "messages": [{"role": "user", "content": "Say OK"}]
  }'
```

**Structured JSON schema:**

```bash
curl http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3:4b",
    "temperature": 0,
    "reasoning_effort": "none",
    "messages": [{"role": "user", "content": "Evaluate if Paris is in France."}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "reflection",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {
            "supported": { "type": "boolean" },
            "confidence": { "type": "number" },
            "retrieve_again": { "type": "boolean" },
            "new_query": { "type": "string" },
            "reason": { "type": "string" }
          },
          "required": ["supported", "confidence", "retrieve_again", "new_query", "reason"],
          "additionalProperties": false
        }
      }
    }
  }'
```

---

### 5.6 Hybrid WSL2 + Windows dev workflow

- **Backend + Docker + Ollama run in WSL2 Ubuntu 24.04** using dedicated conda env `self-rag` (`python=3.12`) and `./start.sh` (backend-only, zero Node/`npm`).
  - `uvicorn` binds to `--host 0.0.0.0 --port 8000` so Windows reaches `http://localhost:8000/api` via WSL2 localhost forwarding.
  - Because `/mnt/d/` (9P) does not emit Linux `inotify` events, `start.sh` automatically enables **`watchfiles` polling** (`WATCHFILES_FORCE_POLLING=true`) watching both `*.py` and `.env` (excluding `.venv/`, `temp_uploads/`, `__pycache__/`, and `*.db`).
- **Frontend runs natively on Windows** (`cd d:\self-rag\frontend && npm run dev`) so `node_modules` keeps Windows native bindings (`@rolldown/binding-win32-x64-msvc`).
- **`start.bat` / `stop.bat`** remain available as a Windows-only fallback.
- If the FastAPI backend stays on the host (current setup), use `http://localhost:11434/v1`. If containerized later, use `http://host.docker.internal:11434/v1` (with `extra_hosts: ["host.docker.internal:host-gateway"]` on Linux).

---

## 6. Code Design & File-by-File Plan

### 6.1 `backend/core/config.py`

Replace Groq-only assumptions with provider-agnostic OpenAI-compatible settings (keep Groq keys optional only if you want easy A/B benchmarking against cloud later):

```python
# Logging
LOG_LEVEL: str = "INFO"  # DEBUG for reasoning-trace lengths & next-summary turns

# LLM Provider (OpenAI-compatible: Ollama, vLLM, HF TGI, Groq)
LLM_BASE_URL: str = "http://localhost:11434/v1"
LLM_API_KEY: str = "ollama"  # Ollama ignores value, OpenAI SDK requires non-empty string
LLM_MODEL: str = "qwen3:4b"
LLM_TIMEOUT_SECONDS: float = 180.0
LLM_DISABLE_THINKING: bool = False  # False keeps Qwen3 thinking enabled for chat answers
REFLECTION_DISABLE_THINKING: bool = True  # Keeps reflection JSON fast (10.4x speedup measured)
STRUCTURED_DISABLE_THINKING_ON_TRUNCATION: bool = True  # Retry without thinking if JSON overflows max_tokens
LLM_MAX_TOKENS: int = 3072
REFLECTION_MAX_TOKENS: int = 2048
MEMORY_SUMMARY_MAX_TOKENS: int = 1500
MEMORY_ENTITY_MAX_TOKENS: int = 1500

# Local embedding & reranker device placement (embeddings on CPU; reranker on GPU in FP16)
EMBEDDING_DEVICE: str = "cpu"
RERANKER_DEVICE: str = "cuda"
RERANKER_FP16: bool = True
RERANKER_BATCH_SIZE: int = 8

# Vision LLM (used by MarkItDown + smart PDF page renderer during ingestion)
VISION_ENABLED: bool = True
VISION_BASE_URL: str = ""  # Empty = falls back to LLM_BASE_URL
VISION_API_KEY: str = ""   # Empty = falls back to LLM_API_KEY
VISION_LLM_MODEL: str = "qwen2.5vl:3b"
VISION_TIMEOUT_SECONDS: float = 120.0
VISION_MAX_RETRIES: int = 2
VISION_RETRY_DELAY_SECONDS: float = 1.5

# Smart PDF figure-page visual extraction (pdfplumber + pypdfium2 -> Vision LLM)
PDF_VISION_ENABLED: bool = True
PDF_VISION_MAX_PAGES: int = 12
PDF_VISION_RENDER_SCALE: float = 1.8
PDF_VISION_MIN_IMAGE_DIM: int = 100
PDF_VISION_MAX_TOKENS: int = 800

# Optional legacy cloud override / benchmark
GROQ_API_KEY: str = ""
```

**Example `.env` profiles:**

| Profile | `LLM_BASE_URL` | `LLM_API_KEY` | `LLM_MODEL` | `VISION_LLM_MODEL` | `LLM_DISABLE_THINKING` / `REFLECTION_DISABLE_THINKING` |
| --- | --- | --- | --- | --- | --- |
| **Local Ollama (default)** | `http://localhost:11434/v1` | `ollama` | `qwen3:4b` | `qwen2.5vl:3b` | `false` / `true` |
| **Prod vLLM / HF TGI** | `https://<your-endpoint>/v1` | `<token>` | `<hf-repo-id>` | `<vl-repo-id>` | model-dependent |
| **Cloud Groq (benchmark)** | `https://api.groq.com/openai/v1` | `<groq-key>` | `openai/gpt-oss-120b` | `qwen/qwen3.6-27b` | `false` / **`false`** *(Groq `gpt-oss` accepts `low`/`medium`/`high`, not `"none"`)* |

> Remember: `backend/.env` and `backend/.env.*` are in `.gitignore`. Keep real secrets out of git; document defaults directly in `config.py` and this doc (or add a root `.env.example` if desired).

---

### 6.2 `backend/services/llm_client.py` *(New shared module)*

Single place owning OpenAI-compatible clients, timeout settings, thinking-mode toggle, and defensive JSON parsing.

**Responsibilities:**

1. **Shared clients:**
   - `get_async_llm_client() -> AsyncOpenAI` (used by `generation.py`, `reflection.py`, `memory.py`)
   - `get_sync_vision_client() -> OpenAI | None` (used by `ingestion.py` / `MarkItDown`, returns `None` if `not settings.VISION_ENABLED` or no vision model configured)
2. **Reasoning-tag & code-fence sanitizer:**
   - `strip_thinking_and_fences(raw: str) -> str`
     - Removes `<think>...</think>` blocks (including unclosed trailing `<think>` defensively if truncated)
     - Strips surrounding markdown code fences (```` ```json ... ``` ```` or ```` ``` ... ``` ````)
3. **Robust JSON extractor & Pydantic validator:**
   - `extract_json_object(raw: str) -> dict[str, Any]`
     - Tries `json.loads(cleaned)` first
     - If leading/trailing prose exists around a JSON object, extracts the balanced `{ ... }` span (respecting strings/escapes, or regex fallback) and retries `json.loads`
     - Raises `ValueError` with a short truncated snippet of the raw output for structured logging (never swallows silently!)
4. **Structured completion helper:**
   - `chat_completion(messages, *, model=None, temperature=None, max_tokens=None) -> str`
     - Passes `extra_body={"reasoning_effort": "none"}` only when `settings.LLM_DISABLE_THINKING` is `True` (and gracefully omits it if a provider rejects unknown params, e.g. via config flag)
   - `structured_completion(messages, schema_model: type[T], *, schema_name: str, temperature=0.0, max_tokens=None) -> T`
     - Attempts strict OpenAI `response_format={"type": "json_schema", "json_schema": {"name": schema_name, "strict": True, "schema": schema}}`
     - Ensures `additionalProperties: False` on object schemas for strict mode compatibility
     - Validates parsed JSON through `schema_model.model_validate(data)`
     - Logs a warning with `schema_name` and raw output preview if parsing or validation fails (no silent failure)
     - Fallback path: if a server/model rejects `json_schema` (HTTP 400), optionally retry once with `response_format={"type": "json_object"}` + `extract_json_object` + Pydantic validation.
5. **Lightweight health check helper:**
   - `check_llm_health() -> dict` — pings `GET {LLM_BASE_URL}/models` with a short timeout and reports:
     - `reachable: bool`
     - `base_url: str`
     - `available_models: list[str]`
     - `configured_llm_present: bool`
     - `configured_vision_present: bool`

---

### 6.3 `backend/services/generation.py`

- Remove `AsyncGroq` client import/init.
- Call `llm_client.chat_completion(...)`.
- Preserve exact grounding prompt and `"I could not find sufficient evidence in the uploaded documents."` fallback wording.
- Apply `strip_thinking_and_fences` on the answer? Strip only `<think>...</think>` (never strip legitimate markdown code blocks from user answers!).
- Add clear error handling if Ollama is unreachable (`APIConnectionError` / `APITimeoutError` → raise readable message instead of obscure traceback).

---

### 6.4 `backend/services/reflection.py`

- Remove `AsyncGroq`.
- Define strict Pydantic schema:

```python
class ReflectionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supported: bool
    confidence: float = Field(ge=0.0, le=1.0)
    retrieve_again: bool
    new_query: str
    reason: str
```

- Call `structured_completion(..., schema_model=ReflectionOutput, schema_name="self_rag_reflection", temperature=settings.LLM_TEMPERATURE, max_tokens=400)`.
- Clamp/validate `confidence` in `[0.0, 1.0]`.
- On failure (parse/validation/connection), **log the full reason + truncated raw output** and return a clear typed fallback (`supported=False, confidence=0.0, retrieve_again=False, new_query="", reason="Reflection parse failed: ..."`).
- Note: also consider checking whether `supported=True` should force `retrieve_again=False` so small models don't contradict themselves.

---

### 6.5 `backend/services/memory.py`

- Remove `AsyncGroq`.
- **Summary call:** switch to `llm_client.chat_completion(...)` with `max_tokens=350` and strip `<think>` tags before storing `session.rolling_summary`. Guard against empty output (keep `current_summary` if the model returned blank text).
- **Entity extraction call:**
  - Switch to `llm_client.chat_completion(..., response_format={"type": "json_object"})` (since entity keys are dynamic, strict `additionalProperties: false` schema doesn't fit cleanly — use `json_object` mode + `extract_json_object`).
  - Validate that parsed result is a `dict` (and values are JSON-serializable strings/primitives/lists/dicts; coerce or reject non-dict outputs like JSON arrays).
  - On parse failure: **log a warning with truncated raw output** and preserve `current_entities` so memory is never wiped or corrupted silently.
  - Note: in `update_memory()`, log failures explicitly (already uses `logger.exception`).

---

### 6.6 `backend/services/ingestion.py`

- Removed hardcoded Groq URL & `GROQ_API_KEY` check; wired `get_sync_vision_client()` + `settings.VISION_LLM_MODEL`.
- **Smart PDF visual extraction** (because `MarkItDown`'s `PdfConverter` only runs `pdfplumber`/`pdfminer` and never calls `llm_client` for PDFs):
  - `_detect_pdf_figure_pages()` inspects each page with `pdfplumber` for large embedded images (`>= 100×100 pt`), vector diagrams (`>= 15` curves), or line-start figure captions (`Fig. N.`, `Figure N:`, `Scheme N`, `Diagram N`), capped by `PDF_VISION_MAX_PAGES`.
  - `_render_pdf_page_to_jpeg_base64()` renders flagged pages with `pypdfium2` (clamped to `1600 px`, JPEG quality `85`) so **both vector drawings and text labels/captions stay together**.
  - `_describe_pdf_page_with_vision()` calls local `qwen2.5vl:3b` with **warn + retry + skip-page fallback**. Pages with verified `has_large_image=True` omit the `NO_VISUALS` bailout so real figures are always described; vector/caption-only pages allow `NO_VISUALS` to filter publisher logos/abstracts.
  - `_split_document_into_chunks()` keeps each `### [Visual Description — Page N]` block intact (up to `max(2 × chunk_size, 1800)` chars) so titles never separate from bodies; overflow continuation chunks repeat the header with `(continued)`.
- **Non-PDF formats** (`.pptx`, `.docx`, standalone images): `MarkItDown` + `qwen2.5vl:3b` with retry (`VISION_MAX_RETRIES=2`), falling back to text-only for documents and raising HTTP `503` for standalone images.
- Runs extraction via `asyncio.to_thread()` so FastAPI stays responsive during vision calls.

### 6.7 `backend/api/main.py`, `backend/api/routes.py`, & `backend/services/retrieval.py`

- Configured structured timestamped logging (`LOG_LEVEL`, default `INFO`) in `main.py`, silencing noisy `httpx`, `httpx2`, `httpcore`, `httpcore2`, `urllib3`, and `pdfminer`.
- Added `GET /api/health/llm` calling `llm_client.check_llm_health()` and mapped unreachable-LLM / image-vision `RuntimeError`s to HTTP `503`.
- Added compact telemetry logs across ingestion, PDF vision, retrieval/reranking, LLM calls (`ms`, `content`/`reasoning` chars, `tok=prompt->completion`), reflection verdicts, memory triggers, and end-to-end chat latency.

### 6.8 `backend/pyproject.toml`

- Updated `"sqlalchemy>=2.0.51"` → `"sqlalchemy[asyncio]>=2.0.51"` so fresh Linux/conda installs pull `greenlet` automatically.
- Kept `openai>=2.48.0` (used for Ollama/vLLM/TGI/Groq).
- `groq>=1.6.0` remains unused in `pyproject.toml` solely for optional side-by-side cloud benchmarking (zero remaining imports in `backend/services/` or `backend/api/`).

### 6.9 Startup Scripts (Windows + Linux)

- **`start.sh` / `stop.sh` (Linux / WSL2, LF endings):** Backend-only (`Ollama` check → `docker compose up -d` → `conda activate self-rag` → `uvicorn --host 0.0.0.0 --port 8000` with automatic `watchfiles` polling for `*.py` + `.env` over `/mnt/d/`).
- **`start.bat` (Windows):** Checks local Ollama reachability and remains a Windows-only fallback.

---

## 7. Known Edge Cases & Mitigations

| Risk | Mitigation |
| --- | --- |
| **6 GB VRAM thrashing between text, vision & reranker** | `OLLAMA_MAX_LOADED_MODELS=1` + `OLLAMA_NUM_PARALLEL=1` + `OLLAMA_FLASH_ATTENTION=1` + `EMBEDDING_DEVICE=cpu` + `RERANKER_FP16=True` + `RERANKER_BATCH_SIZE=8` (~1.5 GB reranker + ~3.2 GB `qwen3:4b` ≈ 4.7 GB). Set `RERANKER_DEVICE=cpu` in `.env` if `qwen2.5vl:3b` runs tight during ingestion. |
| **`qwen3:4b` leaks `<think>...</think>` or overflows `max_tokens`** | `strip_thinking()` strips thinking tags; `REFLECTION_DISABLE_THINKING=True` keeps reflection fast & deterministic; `STRUCTURED_DISABLE_THINKING_ON_TRUNCATION=True` auto-retries with `reasoning_effort="none"` if a thinking call truncates. |
| **Small local models emit fenced or prose-wrapped JSON** | 3-tier `structured_completion()` (`json_schema` → `json_object` → plain prompt nudge) + `extract_json_object()` + Pydantic validation + explicit warning logs. |
| **Contradictory reflection flags** (`supported=True, retrieve_again=True`) | Post-validation in `reflection.py` forces `retrieve_again=False` and `new_query=""` when `supported=True`. |
| **PDF figures skipped by `MarkItDown` `PdfConverter`** | Smart figure-page detection (`pdfplumber`) + page rendering (`pypdfium2`) + `qwen2.5vl:3b`; omits `NO_VISUALS` bailout when `has_large_image=True`. |
| **Chunker splits figure title from description** | `_split_document_into_chunks()` keeps `[Visual Description — Page N]` blocks intact up to `max(2×chunk_size, 1800)` chars and repeats the header on continuations. |
| **Chat LLM rejects `[Visual Description]` as "not a picture"** | Both `generation.py` and `reflection.py` explicitly instruct the model that `[Visual Description — Page N]` sections are authoritative content of figures/diagrams. |
| **First Vision call is slow / fails transiently** | `VISION_TIMEOUT_SECONDS=120.0`, `VISION_MAX_RETRIES=2`, skip-page fallback for PDFs, text-only fallback for Office docs, HTTP `503` for standalone images. |
| **Ollama server not running or stale `.env` model** | `GET /api/health/llm` reports `reachable`, `configured_llm_present`, and `configured_vision_present`; `APIConnectionError` returns clear HTTP `503`. |
| **Model silently runs on CPU instead of GPU** | Verified via `ollama ps` (`100% GPU`). |
| **Legacy `entity_register` / `rolling_summary` wiped on bad JSON** | Preserves existing values when JSON parsing fails or summary comes back empty. |
| **Future Dockerized backend can't reach host `localhost:11434`** | Document `host.docker.internal:11434/v1` and `OLLAMA_HOST=0.0.0.0:11434` caveat. |

---

## 8. Verified Live Results & Interview Benchmark

### Functional verification completed

- `ollama ps` confirmed `qwen3:4b` at **`100% GPU`** (3.2 GB VRAM) and `qwen2.5vl:3b` pulled & serving on Ollama **`0.40.26`**.
- `GET /api/health/llm` returned `reachable: true`, `configured_llm_present: true`, `configured_vision_present: true`, `thinking_enabled: true`.
- Unit test script (`verify_ollama_migration.py`) passed **9/9** checks (config defaults, `<think>` stripping preserving code blocks, balanced JSON extraction, strict schema, reflection contradiction normalization, 3-tier fallback + truncation recovery, smart PDF vision retry + `NO_VISUALS` filtering + intact visual chunking, and memory state preservation).
- End-to-end multimodal test on `1-s2.0-S1877050925029461-main.pdf` (`"Proposed YOLO-CapsNet Hybrid Model tell me about this picture ??"`) succeeded locally with **zero Groq calls**.

### Measured results — same PDF & question (RTX 3050 6 GB, WSL2)

| Metric | Before (no PDF vision + thinking on reflection) | After (smart PDF vision + `REFLECTION_DISABLE_THINKING=True`) |
| --- | --- | --- |
| **Answer quality** | *"I could not find sufficient evidence..."* | Complete breakdown of **Fig. 2: Proposed YOLO-CapsNet Hybrid Model** (YOLOv11 + CapsNet + feedback arrows) |
| **Top rerank scores** (`bge-reranker-large`, CPU) | `0.394` (text only) | **`0.897` & `0.851`** (`[Visual Description — Page 4]` + `(continued)`) |
| **Retrieval + rerank latency** | `15.1 s` | `13.4 s` |
| **Generation latency** (`qwen3:4b`, thinking=ON) | `28.0 s` (`2,540` ch reasoning, `777` ch content) | `32.7 s` (`2,026` ch reasoning, `2,172` ch content) |
| **Reflection latency** (`qwen3:4b`) | `38.6 s` (`8,439` ch reasoning, `1,849` tok) | **`3.7 s`** (`0` ch reasoning, `130` tok) — **10.4× faster** |
| **Total end-to-end latency** | `81.7 s` | **`49.9 s`** (39% faster) |
| **Grounding verdict** | Parse fail / rejected figure | **`Grounded (95%)`** on Iteration 1 |
| **Cloud API calls** | Groq API | **0** |

> **Update (post-benchmark, measured live on RTX 3050 6 GB):**
> - **GPU FP16 reranker:** `RERANKER_DEVICE="cuda"`, `RERANKER_FP16=True`, `RERANKER_BATCH_SIZE=8` (safe CPU fallback when CUDA is unavailable; model remains `BAAI/bge-reranker-large`). Rerank dropped `13,369 ms` (CPU) → **`1,447 ms` cold** / **`374–420 ms` warm** (**33–36× faster**).
> - **Co-resident VRAM (`nvidia-smi`):** **`5,096 MiB / 6,144 MiB`** (`llama-server` running `qwen3:4b` + `python3.12` running `bge-reranker-large` FP16, ~1 GiB headroom, `qwen3:4b` at ~46 tok/s). Set `RERANKER_DEVICE=cpu` in `.env` if `qwen2.5vl:3b` runs tight during heavy PDF vision ingestion.
> - **Pre-generation query-rewrite gate + bibliography filter:** On Turn-1 `"explain the methodology please"` (zero memory), Iteration 1 scored `0.003` (`< 0.050`), skipped the wasted `40.9 s` draft, filtered bibliography/copyright chunks, rewrote in `3.8 s`, and pulled **all top-5 chunks ≥ `0.95`** (`0.992` top, including both Fig. 2 visual chunks) in `397 ms` — total **`87.3 s` → `45.6 s`** with chat thinking still **ON**.
> - **Memory fix (`memory.py`):** Added `MEMORY_DISABLE_THINKING=True`, `MAX_MEMORY_ANSWER_CHARS=800`, tighter token budgets (`500`/`700`), and scalar ID captures (`session_id`, `chat_hist_id`) to eliminate Turn-3 `MissingGreenlet` crashes and token-repeat loops.
> - **SSE streaming, PDF spacing fix, tests & cleanup:** Added `POST /api/chat/stream` with live stage/thinking/token streaming in `ChatPage.tsx`, PDFium two-column spacing + shadow-glyph fallback in `ingestion.py`, formal test suite (`backend/tests/test_pipeline.py`), benchmark CLI (`backend/scripts/benchmark_rag.py`), updated `README.md`, and removed unused `groq` from `backend/pyproject.toml`.

---

## 9. Implementation Status

1. [x] Install & verify Ollama (`0.40.26`) in WSL2 + pull `qwen3:4b` and `qwen2.5vl:3b` + confirm `100% GPU`.
2. [x] Update `backend/core/config.py` with provider-agnostic LLM, PDF vision, thinking, logging, and CPU device-pinning settings.
3. [x] Add `backend/services/llm_client.py` (shared clients, sanitizer, JSON extractor, 3-tier `structured_completion`, truncation recovery, health check).
4. [x] Migrate `generation.py`, `reflection.py`, `memory.py`, and `ingestion.py` (with smart PDF visual rendering & intact figure chunking).
5. [x] Add `GET /api/health/llm`, HTTP `503` error mapping, and structured logging across `main.py`, `routes.py`, `retrieval.py`, `reflection.py`, `memory.py`, and `ingestion.py`.
6. [x] Update `backend/pyproject.toml` (`sqlalchemy[asyncio]`), `start.bat`, and add backend-only `start.sh` / `stop.sh` with `watchfiles` polling.
7. [x] Pass all 9 unit checks and verify end-to-end multimodal Q&A against `1-s2.0-S1877050925029461-main.pdf`.
8. [x] Record real benchmark numbers and push `feature/local-ollama-hf`.
