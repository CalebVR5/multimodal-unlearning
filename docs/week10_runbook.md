# Week 10 runbook (Week B, Nov 9 to 15): figures and full report draft

A5 (utility) is already done, so this week has no Spark work: just figures and the report.
Changes prepared on Nov 6:
- `scripts/analyze_week9.py` now also writes `per_robot` values into `stats.json` (F4 needs them).
- New `scripts/make_figures.py` builds F1 to F4 into `outputs/week10/figures/` (png + pdf).

## 1. On the Mac: regenerate the analysis and build the figures (about 5 min)

```bash
cd ~/Desktop/"CSC 422"/multimodal-unlearning
source .venv/bin/activate
python scripts/analyze_week9.py      # use the Mac venv: other numpy versions shift a p-value in the 4th decimal
git diff --stat outputs/week9/analysis   # expect only stats.json to change (it gains the per_robot key)
python scripts/make_figures.py
open outputs/week10/figures
```

Check each figure:
- **F1** `F1_transfer_matrix`: selected point almost all near 0, strong point with a dark text cell for
  language_text and dark image/name cells for language_image and language_paired.
- **F2** `F2_forget_vs_retain_steps`: forget loss and retained drop rise together. This shows why the
  selected point is a bounded null.
- **F3** `F3_recovery_curves`: unlearned (red) above scratch (grey) in the four language pairs, not
  clearly above it for vision_image.
- **F4** `F4_per_robot_effects`: H1 left of 0, everything else right of 0. language_image and vision_image are the two that fail Holm.

## 2. Commit

```bash
git add scripts/analyze_week9.py scripts/make_figures.py outputs/week9/analysis outputs/week10/figures docs/week10_runbook.md
git commit -m "Week B: report figures F1-F4; per-robot values in stats.json"
git push origin main
```

## 3. Report draft (rest of the week)

Write `docs/report.md` with the structure from `final_phase_plan.md`, about one day per two sections:

| section | sources |
|---|---|
| 1 Question and motivation | research_proposal.md |
| 2 Related work | the four proposal papers |
| 3 Benchmark and model | Weeks 2 to 5 reviews (20 robots, Qwen2.5-VL-3B + LoRA) |
| 4 Fold design and conditions | analysis_plan.md, week8_plan.md |
| 5 Results: the matrix | F1, transfer_matrix.md |
| 6 Results: asymmetry (H1 to H3) | stats.md, F4 |
| 7 Results: reactivation (H4) | F3, stats.md reactivation detail |
| 8 Robustness, response quality, utility | transfer_matrix.md robustness split, response_quality.md, utility/summary.md |
| 9 Limitations | list in final_phase_plan.md §3 Week C, plus the acquisition cost of about 5 ScienceQA points |
| 10 Conclusion | final_phase_plan.md §1 answer |

Rules: label confirmatory vs exploratory everywhere (A5 utility and Holm are exploratory/sensitivity).
Fold 0 and the Week 7 step-100 observation are development only.

**Gate (end of Week B):** the four figures are committed, and a complete report draft has every number
traceable to an `outputs/` file.
