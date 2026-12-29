# Self-RAG

A local-first **Self-Reflective Retrieval-Augmented Generation (Self-RAG)** platform with multimodal PDF figure understanding, real-time **SSE token streaming**, rolling conversation memory, and full observability — running **100% locally on a 6 GB laptop GPU** via Ollama and Hugging Face open-weights models.

> **Provider-agnostic design:** Local dev points at Ollama (`http://localhost:11434/v1`). Switching to **vLLM**, **Hugging Face TGI**, or **Groq** requires only `.env` changes — zero code edits.

---

## Key Features

- **Self-RAG Reflection Loop (`backend/services/reflection.py`):**
  - **Pre-generation query-rewrite gate:** Skips wasting a full draft when Iteration 1 rerank score `< 0.05`, filters bibliography/copyright chunks, and rewrites the query using domain terms (~`3.8 s`).
  - **Strict JSON grounding verifier:** 3-tier `structured_completion()` (`json_schema` → `json_object` → plain JSON nudge) with Pydantic validation and thinking-truncation recovery.
- **SSE Token Streaming (`POST /api/chat/stream`):** Streams live pipeline stages (`retrieving`, `rewriting`, `generating`, `reflecting`, `saving`), expandable live `<think>` reasoning deltas, and real-time Markdown answer tokens.
- **Smart Multimodal PDF Ingestion (`backend/services/ingestion.py`):**
  - Detects figure-bearing PDF pages (`pdfplumber`: large images, vector curves, figure captions), renders bounded pages (`pypdfium2`, thread-safe `_PDFIUM_LOCK`), and describes them via local **`qwen2.5vl:3b`**.
  - Keeps `[Visual Description — Page N]` blocks intact during chunking (with `(continued)` headers on overflow).
  - Automatic **PDFium text-spacing fallback** when `MarkItDown`/`pdfplumber` collapses spaces or duplicates fake-bold shadow glyphs on two-column academic PDFs.
- **GPU FP16 Reranking (`backend/services/reranker.py`):** Runs `BAAI/bge-reranker-large` in FP16 (`batch_size=8`, safe CPU fallback on CPU-only PyTorch), keeping embeddings (`BAAI/bge-small-en-v1.5`) on CPU so both the reranker and `qwen3:4b` fit inside **6 GB VRAM** (`5,096 / 6,144 MiB`).
- **Rolling Summary + Entity Memory (`backend/services/memory.py`):** Compresses every 3 turns with non-thinking mode and capped exchange lengths; preserves prior state on parse failures and guards async SQLAlchemy scalar IDs against `MissingGreenlet`.
- **Dashboard & Observability UI (`frontend/`):** Dataset management, conversation history sidebar, Self-RAG reflection trace viewer, query-rewrite history, KPI analytics, and memory inspector.

---

## Quick Start — Recommended Hybrid Setup (WSL2 Backend + Windows Frontend)

Running Ollama + Docker + FastAPI inside **WSL2 Ubuntu** (native CUDA GPU) and React/Vite on **Windows** avoids cross-OS `node_modules` issues and gives full GPU acceleration.

### 1. One-time WSL2 setup (Ollama + Conda)

```bash
# Install Ollama (version >= 0.7.0 required for qwen2.5vl:3b)
sudo apt-get update && sudo apt-get install -y zstd
curl -fsSL https://ollama.com/install.sh | sh

# Configure 6 GB VRAM guardrails so text & vision models swap cleanly
sudo mkdir -p /etc/systemd/system/ollama.service.d
sudo tee /etc/systemd/system/ollama.service.d/override.conf >/dev/null <<'EOF'
[Service]
Environment="OLLAMA_MAX_LOADED_MODELS=1"
Environment="OLLAMA_NUM_PARALLEL=1"
Environment="OLLAMA_FLASH_ATTENTION=1"
Environment="OLLAMA_KEEP_ALIVE=5m"
EOF
sudo systemctl daemon-reload && sudo systemctl restart ollama

# Pull local Hugging Face models
ollama pull qwen3:4b
ollama pull qwen2.5vl:3b

# Create isolated Python 3.12 conda env
conda create -n self-rag python=3.12 -y
conda activate self-rag
pip install uv
cd /mnt/d/self-rag/backend
uv pip install --python $(which python) -r pyproject.toml
uv pip install --python $(which python) watchfiles
```

Verify `backend/.env` points to Ollama (no Groq key needed):

```env
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen3:4b
LLM_DISABLE_THINKING=false
REFLECTION_DISABLE_THINKING=true
MEMORY_DISABLE_THINKING=true
VISION_ENABLED=true
VISION_LLM_MODEL=qwen2.5vl:3b
EMBEDDING_DEVICE=cpu
RERANKER_DEVICE=cuda
RERANKER_FP16=true
```

### 2. Start Services

**WSL2 (Ollama + Docker + FastAPI backend with `watchfiles` auto-reload):**
```bash
sudo systemctl start ollama
cd /mnt/d/self-rag
./start.sh
```

**Windows PowerShell (Frontend only):**
```powershell
cd d:\self-rag\frontend
npm install   # first time only (or after switching from WSL2)
npm run dev
```

Open **`http://localhost:5173`** (API health check: **`http://localhost:8000/api/health/llm`**).

### 3. Stop Services

- **Frontend (Windows):** `Ctrl+C`
- **Backend (WSL2):** `Ctrl+C`
- **Docker DBs (WSL2):** `./stop.sh`
- **Ollama (WSL2, optional):** `sudo systemctl stop ollama` *(otherwise models auto-unload after 5m idle)*

### Windows-Only Fallback

Double-click **`start.bat`** / **`stop.bat`** to launch Docker, backend (`uv run uvicorn api.main:app --reload`), and frontend on Windows. (CPU-only PyTorch on Windows automatically falls back `RERANKER_DEVICE` to CPU.)

---

## Key API Endpoints

| Method & Path | Description |
| --- | --- |
| `GET /health` | Basic API liveness check |
| `GET /api/health/llm` | Verifies Ollama reachability and configured text/vision models |
| `POST /api/documents/upload` | Ingests PDF/Office/text/image documents with smart PDF vision & spacing fix |
| `POST /api/chat` | Non-streaming Self-RAG chat endpoint |
| `POST /api/chat/stream` | **SSE streaming** Self-RAG chat endpoint (live stages, thinking, tokens) |
| `GET /api/observability` | KPIs, dataset stats, query rewrites, traces, and memory sessions |
| `GET/POST/DELETE /api/datasets` | Dataset management |
| `GET/POST/PUT/DELETE /api/.../sessions` | Conversation history management |

---

## Testing & Benchmarking

### Unit Tests

```bash
cd backend
python tests/test_pipeline.py
# or, if pytest is installed:
pytest tests/test_pipeline.py
```

### Benchmark Script

Run against any live backend config (Ollama thinking ON/OFF, vLLM, or Groq via its OpenAI-compatible URL):

```bash
cd backend
python scripts/benchmark_rag.py --dataset-id 5 --label "ollama-qwen3:4b-think-on" --json-out bench_think_on.json
```

### Measured Single-Query Benchmarks (RTX 3050 6 GB, WSL2)

| Optimization Step | Metric | Before | After |
| --- | --- | --- | --- |
| Smart PDF Vision (`qwen2.5vl:3b`) | Top rerank scores on Fig. 2 query | `0.394` (no figure) | **`0.897` & `0.851`** (`Grounded 95%`) |
| Disable thinking on Reflection | Reflection latency (`qwen3:4b`) | `38.6 s` (`1,849` tok) | **`3.7 s`** (`130` tok, **10.4× faster**) |
| Reranker to GPU FP16 (`batch_size=8`) | `bge-reranker-large` rerank latency | `13,369 ms` (CPU) | **`1,447 ms` cold / `397 ms` warm** (**33.7× faster**) |
| Pre-gen rewrite gate + bib filter | Turn-1 `"explain the methodology please"` | `87.3 s` (wasted draft) | **`45.6 s`**, all top-5 ≥ **`0.95`** (`0.992` top) |
| Co-resident GPU memory (`nvidia-smi`) | `qwen3:4b` + `bge-reranker-large` FP16 | CPU rerank | **`5,096 / 6,144 MiB`** (~1 GiB headroom) |

*(Multi-question Groq vs local `qwen3:4b` thinking ON/OFF table can be generated directly with `scripts/benchmark_rag.py` once run against each `.env` profile.)*

---

## Database Credentials (Docker)

- **Host:** `localhost`
- **Port:** `5433`
- **Database:** `self_rag_v2`
- **Username:** `user_v2`
- **Password:** `password_v2`

Full architecture & migration notes: [docs/local-ollama-implementation.md](docs/local-ollama-implementation.md).
