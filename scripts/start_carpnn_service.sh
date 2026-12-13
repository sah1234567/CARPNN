#!/usr/bin/env bash
set -euo pipefail

# Start the standalone CARPNN HTTP service in a dedicated tmux session (default: carpnn-service).
# Usage:
#   ./scripts/start_carpnn_service.sh [--config /path/to/local.json] [--session carpnn-service] [--host 127.0.0.1] [--port 8210]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd -P)"

CONFIG_PATH="${CARPNN_CONFIG_PATH:-$REPO_DIR/config/local.json}"
SESSION_NAME="${CARPNN_SERVICE_TMUX:-carpnn-service}"
HOST_OVERRIDE=""
PORT_OVERRIDE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG_PATH="$2"
      shift 2
      ;;
    --session)
      SESSION_NAME="$2"
      shift 2
      ;;
    --host)
      HOST_OVERRIDE="$2"
      shift 2
      ;;
    --port)
      PORT_OVERRIDE="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -f "$REPO_DIR/local_env.sh" ]]; then
  # shellcheck disable=SC1091
  source "$REPO_DIR/local_env.sh"
fi

PYTHON_BIN="${CARPNN_PYTHON:-$REPO_DIR/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "CARPNN Python interpreter not executable: $PYTHON_BIN" >&2
  exit 1
fi

if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "Deployment config not found: $CONFIG_PATH" >&2
  exit 1
fi

OUTPUT_DIR="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["output_dir"])' "$CONFIG_PATH")"
mkdir -p "$OUTPUT_DIR/logs"
LOG_FILE="$OUTPUT_DIR/logs/carpnn-service.log"

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  tmux kill-session -t "$SESSION_NAME"
fi

ARGS=(-m carpnn.service --config "$CONFIG_PATH")
if [[ -n "$HOST_OVERRIDE" ]]; then
  ARGS+=(--host "$HOST_OVERRIDE")
fi
if [[ -n "$PORT_OVERRIDE" ]]; then
  ARGS+=(--port "$PORT_OVERRIDE")
fi

tmux new-session -d -s "$SESSION_NAME" \
  bash -ceu '
    repo="$1"; py="$2"; log="$3"; shift 3
    cd "$repo"
    if [[ -f "$repo/local_env.sh" ]]; then
      source "$repo/local_env.sh"
    fi
    export CARPNN_DIR="$repo"
    exec "$py" "$@" >> "$log" 2>&1
  ' carpnn-service "$REPO_DIR" "$PYTHON_BIN" "$LOG_FILE" "${ARGS[@]}"

echo "Started tmux session '$SESSION_NAME' (repo=$REPO_DIR, config=$CONFIG_PATH, log=$LOG_FILE)"
