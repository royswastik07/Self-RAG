#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_ENV="${SELF_RAG_CONDA_ENV:-self-rag}"

echo "================================================="
echo "Starting Self-RAG Backend (Linux / WSL2)..."
echo "================================================="

# 1. Locate & activate conda env first so endpoint resolution matches backend config exactly
if [[ -z "${CONDA_EXE:-}" ]]; then
  for candidate in "${HOME}/miniconda3/bin/conda" "${HOME}/anaconda3/bin/conda"; do
    if [[ -x "${candidate}" ]]; then
      CONDA_EXE="${candidate}"
      break
    fi
  done
fi

if command -v conda >/dev/null 2>&1; then
  CONDA_BASE="$(conda info --base)"
elif [[ -n "${CONDA_EXE:-}" ]]; then
  CONDA_BASE="$(dirname "$(dirname "${CONDA_EXE}")")"
else
  echo "[ERROR] conda not found. Activate '${CONDA_ENV}' manually and run uvicorn."
  exit 1
fi

# shellcheck disable=SC1091
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"

# 2. Resolve LLM_BASE_URL using the same Pydantic Settings loader & precedence as FastAPI
#    (shell env vars > backend/.env [LF or CRLF] > config.py default)
cd "${ROOT_DIR}/backend"
OLLAMA_URL="$(python -c "from core.config import settings; print(settings.LLM_BASE_URL.strip().rstrip('/'))")"
OLLAMA_HEALTH_URL="${OLLAMA_URL%/v1}/api/tags"

echo ""
echo "Checking Ollama at ${OLLAMA_HEALTH_URL}..."
if curl -fsS --max-time 3 "${OLLAMA_HEALTH_URL}" >/dev/null 2>&1; then
  echo "[OK] Ollama is reachable."
else
  echo "[WARN] Ollama is not reachable at ${OLLAMA_HEALTH_URL}."
  echo "       Start it with: sudo systemctl start ollama"
  echo "       (or manually with OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KEEP_ALIVE=5m ollama serve)"
fi

# 3. Start Docker databases
echo ""
echo "Starting Docker databases (PostgreSQL & Qdrant)..."
cd "${ROOT_DIR}"
docker compose up -d

# 4. Run Backend (FastAPI) bound to 0.0.0.0 so Windows frontend can reach localhost:8000
echo ""
echo "Starting Backend (FastAPI) using conda env '${CONDA_ENV}'..."
echo "  Backend : http://localhost:8000 (health: /api/health/llm)"
echo "  Ollama  : ${OLLAMA_URL}"
echo "  Frontend: run 'npm run dev' on Windows in d:\\self-rag\\frontend"
echo "Press Ctrl+C to stop the backend."
cd "${ROOT_DIR}/backend"

RELOAD_ARGS=(
  --reload
  --reload-dir .
  --reload-exclude '.venv/*'
  --reload-exclude 'temp_uploads/*'
  --reload-exclude '__pycache__/*'
  --reload-exclude '*.db'
  --reload-delay 0.5
)

if python -c "import watchfiles" >/dev/null 2>&1; then
  export WATCHFILES_FORCE_POLLING=true
  RELOAD_ARGS+=(--reload-include '*.py' --reload-include '.env')
  echo "  Reload  : watchfiles polling (.py + .env)"
else
  echo "  Reload  : StatReload (.py only — run 'uv pip install watchfiles' for .env auto-reload)"
fi

exec uvicorn api.main:app --host 0.0.0.0 --port 8000 "${RELOAD_ARGS[@]}"
