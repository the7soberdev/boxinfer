#!/bin/bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MLX_MODEL:-LiquidAI/LFM3-1.7B-MLX-4bit}"
HOST="${MLX_HOST:-0.0.0.0}"
PORT="${MLX_PORT:-8080}"
SPEC_MODE="${MLX_SPEC_MODE:-off}"
DRAFT_MODEL="${MLX_DRAFT_MODEL:-}"

ARGS=(--host "$HOST" --port "$PORT" --model "$MODEL" --spec-mode "$SPEC_MODE")
if [ -n "$DRAFT_MODEL" ]; then
  ARGS+=(--draft-model "$DRAFT_MODEL")
fi

exec python3 "$DIR/server.py" "${ARGS[@]}" "$@"
