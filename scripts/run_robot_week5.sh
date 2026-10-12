#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export USER="${USER:-robot-$(id -u)}"
export LOGNAME="${LOGNAME:-$USER}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/torchinductor-$(id -u)}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton-$(id -u)}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
cd "$TASK_ROOT"
# Logs outside run_dir so preflight/init cannot silently reserve the experiment.
mkdir -p outputs/week5/console
TASK_LOG="outputs/week5/console/${1:-stage}_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
"${ROBOT_PYTHON:-python}" scripts/run_week5.py "$@" 2>&1 | tee "$TASK_LOG"
