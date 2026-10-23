# Week 7 results review

Sources: `outputs/week7/analysis/confirmatory_summary.md` (regenerate with `python scripts/analyze_week7.py`), `outputs/week7/*/*/selection.json`, `outputs/week7/selectivity/`. Both seeds pooled. Frozen configuration: capped ascent (cap 1.6), lr 1e-4, selection on validation selectivity with attribute-scoped retention caps.

## Development (fold 0, validation)

- NPO (beta 0.1) damaged retained robots far more than capped ascent (retained drop 0.29-0.53 at step 100 for the language conditions vs 0.0-0.23), so capped ascent was frozen.
- Capped `language_text` at step 100 was the standout: forget loss 47% / 64% (seeds 422 / 423), selectivity +43 / +58 pts, retention within budget.

## Confirmatory (folds 1-4, held-out eval, at each fold's selected step)

| condition | mean selectivity (pts) | 95% CI (robots) | note |
|---|---|---|---|
| language_text | +2.7 | [-0.3, +7.9] | selected step 0 in folds 2-4, so no unlearning was applied |
| language_image | +0.1 | [-2.0, +3.0] | null |
| language_paired | +4.9 | [+1.2, +8.8] | control +2.3; treatment minus control +2.6 [-1.1, +6.7] |
| vision_image | -1.5 | [-2.2, -0.7] | forget robots lose slightly less than others (control is -1.1) |

1. **The frozen result is mostly null.** The retention caps rejected nearly every checkpoint with real forgetting, so selection fell back to step 0 or to steps with at most a few lost answers.
2. **Language paired** is the only condition with a positive CI, and it does not separate from the retain-only control (+2.6, CI includes 0). Retain-only training alone makes the untrained forget robots look slightly worse than the protected ones, so part of "selectivity" is retain protection.
3. **Vision LoRA** produced no forgetting at any allowed step.
4. **Probes are uninformative.** At baseline the model is near chance on forced choice (about 25%, chance 20%) and yes/no (about 52%), so they cannot show residual knowledge. They need a redesign before they can support a claim.

## Post-hoc observation (validation split, not part of the frozen analysis)

At step 100 the text route shows strong, selective forgetting in every one of the five folds:

| fold | forget lost (text) | off-target lost | retained net change |
|---|---|---|---|
| 0 | 15/16 | 1/64 | -2.5 |
| 1 | 13/16 | 7/64 | -8.1 |
| 2 | 14/16 | 6/64 | -7.5 |
| 3 | 15/16 | 3/64 | -6.2 |
| 4 | 13/16 | 2/64 | -3.1 |

The retain-only control loses 0/16 and 0/64 on the same route at step 100 in all folds, so the loss comes from the forget term. Folds 1-3 were rejected only by the per-task retention cap (a task has 16 questions, so two flips fail the 10-point cap), not by a broad collapse of retention. Treat this as a hypothesis: the selection rule, not the method, produced the null. It needs a fixed-step held-out evaluation that is labelled exploratory, or a confirmatory re-run with a pre-declared rule.
