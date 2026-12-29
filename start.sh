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

# 2. Check configured OpenAI-compatible LLM provider using backend's authenticated check_llm_health()
#    (shell env vars > backend/.env [LF or CRLF] > config.py default; works for Ollama, vLLM, TGI, Groq)
cd "${ROOT_DIR}/backend"
LLM_HEALTH_JSON="$(python -c "import asyncio, json; from services.llm_client import check_llm_health; print(json.dumps(asyncio.run(check_llm_health(timeout_seconds=3.0))))")"
OLLAMA_URL="$(python -c "from core.config import settings; print(settings.LLM_BASE_URL.strip().rstrip('/'))")"
LLM_REACHABLE="$(python -c "import json, sys; print('true' if json.loads(sys.argv[1]).get('reachable') else 'false')" "${LLM_HEALTH_JSON}")"

echo ""
echo "Checking LLM endpoint at ${OLLAMA_URL}/models..."
if [[ "${LLM_REACHABLE}" == "true" ]]; then
  echo "[OK] LLM server is reachable."
else
  LLM_ERR="$(python -c "import json, sys; print(json.loads(sys.argv[1]).get('error') or 'unreachable')" "${LLM_HEALTH_JSON}")"
  echo "[WARN] LLM server at ${OLLAMA_URL} is not reachable (${LLM_ERR})."
  if [[ "${OLLAMA_URL}" == *"11434"* ]]; then
    echo "       Start Ollama with: sudo systemctl start ollama"
  else
    echo "       Verify LLM_BASE_URL / LLM_API_KEY in backend/.env and that the provider is running."
  fi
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
