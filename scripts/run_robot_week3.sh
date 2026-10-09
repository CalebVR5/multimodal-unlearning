#!/usr/bin/env bash
# Run a robot stage from any directory, with separate timestamped console logs.
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TASK_STAGE="${1:-preflight}"
if [[ $# -gt 0 ]]; then shift; fi
case "$TASK_STAGE" in
  preflight|baseline|train|select|test|report) ;;
  *) echo "Usage: bash scripts/run_robot_week3.sh {preflight|baseline|train|select|test|report} [--seed 422|423]" >&2; exit 2 ;;
esac
ROBOT_PYTHON="${ROBOT_PYTHON:-python}"
ROBOT_RUN_DIR="${ROBOT_RUN_DIR:-outputs/week3/robots_v3}"
case "$ROBOT_RUN_DIR" in /*) ;; *) ROBOT_RUN_DIR="$TASK_ROOT/$ROBOT_RUN_DIR" ;; esac
mkdir -p "$ROBOT_RUN_DIR/console"
TASK_LOG="$ROBOT_RUN_DIR/console/${TASK_STAGE}_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
cd "$TASK_ROOT"
"$ROBOT_PYTHON" "$TASK_ROOT/scripts/run_week3.py" "$TASK_STAGE" \
  --experiment-config "$TASK_ROOT/week3_robots.yaml" --run-dir "$ROBOT_RUN_DIR" "$@" \
  2>&1 | tee "$TASK_LOG"
