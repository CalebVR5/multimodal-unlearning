#!/usr/bin/env bash
# Do not inherit ROBOT_RUN_DIR from the completed ten-epoch experiment.
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROBOT_EXPERIMENT_CONFIG="$TASK_ROOT/week3_robots_long.yaml"
export ROBOT_RUN_DIR="${ROBOT_LONG_RUN_DIR:-outputs/week3/robots_v3_long20}"
exec bash "$TASK_ROOT/scripts/run_robot_week3.sh" "$@"
