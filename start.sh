#!/usr/bin/env bash
# ============================================================================
#  AMPRADE one-click launcher (macOS / Linux)
#
#  - Verifies python3 + node are installed
#  - Creates a venv and installs requirements (idempotent)
#  - Installs frontend deps (idempotent)
#  - Starts backend + frontend, prints PIDs, traps SIGINT to clean up
#  - Opens the dashboard in the default browser
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
LOG="logs/launcher.log"
: > "$LOG"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

require() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "ERROR: '$1' is not installed. Install it and rerun." >&2
    exit 1
  }
}
require python3
require node
require npm

if [ ! -d .venv ]; then
  log "Creating Python virtual environment..."
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

if ! python -c "import fastapi" 2>/dev/null; then
  log "Installing Python dependencies (first run)..."
  pip install --upgrade pip >>"$LOG" 2>&1
  pip install -r requirements.txt >>"$LOG" 2>&1
fi

if [ ! -d frontend/node_modules ]; then
  log "Installing frontend dependencies..."
  (cd frontend && npm install) >>"$LOG" 2>&1
fi

# Kill anything already on :8000
if lsof -ti tcp:8000 >/dev/null 2>&1; then
  log "Killing stale process on :8000"
  lsof -ti tcp:8000 | xargs kill -9 || true
fi

log "Starting backend (FastAPI on :8000)..."
python -m uvicorn api.server:app --host 0.0.0.0 --port 8000 >>logs/backend.log 2>&1 &
BACK_PID=$!
log "  backend PID=$BACK_PID"

log "Starting frontend (Vite on :5173)..."
(cd frontend && npm run dev >>../logs/frontend.log 2>&1) &
FRONT_PID=$!
log "  frontend PID=$FRONT_PID"

cleanup() {
  log "Shutting down..."
  kill "$BACK_PID" "$FRONT_PID" 2>/dev/null || true
  wait 2>/dev/null || true
  log "Goodbye."
}
trap cleanup EXIT INT TERM

# Wait for backend
log "Waiting for backend to come up..."
for _ in $(seq 1 30); do
  if curl -fs http://localhost:8000/health >/dev/null 2>&1; then
    log "Backend is up."
    break
  fi
  sleep 1
done

if command -v open >/dev/null 2>&1; then
  open http://localhost:5173
elif command -v xdg-open >/dev/null 2>&1; then
  xdg-open http://localhost:5173 >/dev/null 2>&1 || true
fi

log "AMPRADE is running."
log "  Dashboard: http://localhost:5173"
log "  API:       http://localhost:8000/docs"
log "Press Ctrl+C to stop."
wait
