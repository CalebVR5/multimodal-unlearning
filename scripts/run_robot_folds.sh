#!/usr/bin/env bash
# CPU-only fold preparation: build | check | validate | coverage. Logs go beside the Week 6 logs.
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
mkdir -p outputs/week6/console
STAGE="${1:?usage: run_robot_folds.sh build|check|validate|coverage}"
LOG="outputs/week6/console/folds_${STAGE}_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
PY="${ROBOT_PYTHON:-python}"
case "$STAGE" in
  build)    "$PY" scripts/build_fold_manifests.py 2>&1 | tee "$LOG" ;;
  check)    "$PY" scripts/build_fold_manifests.py --check 2>&1 | tee "$LOG" ;;
  validate) "$PY" scripts/validate_folds.py 2>&1 | tee "$LOG" ;;
  coverage) "$PY" scripts/validate_folds.py --coverage 2>&1 | tee "$LOG" ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
