#!/usr/bin/env bash
# Regenerate every table and figure in docs/report.md from archived outputs (CPU only, about 5 min).
# Run from the repo root in the Mac .venv (other numpy versions can shift bootstrap p-values in the
# 4th decimal). Needs outputs/week4,7,8 and outputs/week9/utility from the Spark, and
# data/robots_v3_run02 for Figure 0 (skipped with a message if absent).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m unittest discover -s tests
python scripts/analyze_week8.py --confirmatory   # H4 reactivation, strong-point H1-H3
python scripts/analyze_week9.py                  # transfer matrix, response quality, Holm stats, per-robot values
python scripts/run_utility.py analyze            # A5 utility summary
python scripts/make_figures.py                   # Figures 0-4
git status --short outputs                       # expect no changes to tracked outputs
