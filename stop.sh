#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "================================================="
echo "Stopping Self-RAG Backend Databases (Linux)..."
echo "================================================="

cd "${ROOT_DIR}"
docker compose down

echo ""
echo "Docker databases stopped."
echo "(Press Ctrl+C in ./start.sh if the backend is still running.)"
echo "Note: Ollama was left running; stop it manually if desired:"
echo "  sudo systemctl stop ollama"
echo "================================================="
