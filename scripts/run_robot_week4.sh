#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export USER="${USER:-robot-$(id -u)}"
export LOGNAME="${LOGNAME:-$USER}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/torchinductor-$(id -u)}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton-$(id -u)}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
cd "$TASK_ROOT"
python scripts/run_week4.py "$@"
