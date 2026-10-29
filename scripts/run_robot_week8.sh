#!/usr/bin/env bash
# Week 8 wrapper. Usage: run_robot_week8.sh <stage> <config.yaml> [arm|condition|all] [seed]
# stages: preflight plan relearn heldout all status
#   all = plan (if not yet locked) + heldout (confirmatory folds only) + every relearn arm.
#   Finished runs are skipped, so `all` is safe to rerun after an interruption.
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
mkdir -p outputs/week8/console
STAGE="${1:?usage: run_robot_week8.sh <stage> <config> [arm|condition|all] [seed]}"
CONFIG="${2:?config path required}"
WHICH="${3:-all}"
SEED="${4:-}"
PY="${ROBOT_PYTHON:-python}"
RUN_DIR="$("$PY" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['run_dir'])" "$CONFIG")"
ROLE="$("$PY" -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['role'])" "$CONFIG")"
LOG="outputs/week8/console/${STAGE}_$(basename "$CONFIG" .yaml)_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
w8() { "$PY" scripts/run_week8.py "$@"; }
{
  case "$STAGE" in
    preflight|plan|status) w8 "$STAGE" --config "$CONFIG" ;;
    relearn) w8 relearn --config "$CONFIG" --arm "$WHICH" ${SEED:+--seed "$SEED"} ;;
    heldout) w8 heldout --config "$CONFIG" --condition "$WHICH" ${SEED:+--seed "$SEED"} ;;
    all)
      [ -f "$RUN_DIR/plan.json" ] || w8 plan --config "$CONFIG"
      if [ "$ROLE" = confirmatory ]; then w8 heldout --config "$CONFIG" --condition all ${SEED:+--seed "$SEED"}; fi
      w8 relearn --config "$CONFIG" --arm all ${SEED:+--seed "$SEED"}
      w8 status --config "$CONFIG"
      ;;
    *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
  esac
} 2>&1 | tee "$LOG"
