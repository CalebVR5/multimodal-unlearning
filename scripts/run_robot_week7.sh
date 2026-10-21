#!/usr/bin/env bash
# Week 7 wrapper. Usage: run_robot_week7.sh <stage> <config.yaml> [condition|all] [seed]
# stages: preflight init arm smoke train select evaluate probe status
# 'arm' = preflight + init + smoke + train + select for every condition (a development arm in one go).
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
mkdir -p outputs/week7/console
STAGE="${1:?usage: run_robot_week7.sh <stage> <config> [condition|all] [seed]}"
CONFIG="${2:?config path required}"
COND="${3:-all}"
SEED="${4:-}"
PY="${ROBOT_PYTHON:-python}"
LOG="outputs/week7/console/${STAGE}_$(basename "$CONFIG" .yaml)_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
run() { "$PY" scripts/run_week7.py "$@" ${SEED:+--seed "$SEED"}; }
{
  case "$STAGE" in
    preflight|init|status) "$PY" scripts/run_week7.py "$STAGE" --config "$CONFIG" ;;
    smoke|train|evaluate|probe) run "$STAGE" --config "$CONFIG" --condition "$COND" ;;
    select) "$PY" scripts/run_week7.py select --config "$CONFIG" --condition "$COND" ;;
    arm)
      "$PY" scripts/run_week7.py preflight --config "$CONFIG"
      "$PY" scripts/run_week7.py init --config "$CONFIG"
      "$PY" scripts/run_week7.py smoke --config "$CONFIG" --condition all
      "$PY" scripts/run_week7.py train --config "$CONFIG" --condition all
      "$PY" scripts/run_week7.py select --config "$CONFIG" --condition all
      ;;
    *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
  esac
} 2>&1 | tee "$LOG"
