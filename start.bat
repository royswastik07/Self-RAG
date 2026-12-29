@echo off
echo =========================================
echo Starting Self-RAG Environment (Windows)...
echo =========================================

echo.
echo Checking local Ollama LLM server (http://localhost:11434)...
curl -fsS --max-time 3 http://localhost:11434/api/tags >nul 2>&1
if errorlevel 1 (
    echo [WARN] Ollama is not reachable on http://localhost:11434.
    echo        Start Ollama in WSL2 or Windows and ensure qwen3:4b and qwen2.5vl:3b are pulled.
) else (
    echo [OK] Ollama is reachable.
)

echo.
echo Starting Docker databases (Qdrant ^& PostgreSQL)...
cd /d "%~dp0"
call docker compose up -d

echo.
echo Starting Backend (FastAPI)...
start cmd /k "cd /d %~dp0backend && uv run uvicorn api.main:app --reload"

echo.
echo Starting Frontend (React)...
start cmd /k "cd /d %~dp0frontend && npm run dev"

echo.
echo All services started! You can close this window.
echo (The backend and frontend are running in separate terminal windows)
echo =========================================
pause
