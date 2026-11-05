# Primary contrasts with Holm sensitivity (folds 1-4, held-out eval, strong point)

Bootstrap over robots (10,000, numpy seed 8; CIs can differ from analyze_week8.py in the last digit because the resampler differs). Holm is a sensitivity analysis: analysis_plan.md declared none.

| contrast | n robots | mean (pts) | 95% CI | p (bootstrap) | p (Holm) | holds at 0.05 after Holm |
|---|---|---|---|---|---|---|
| H1 leakage (language_text) | 16 | -59.4 | [-73.4, -43.8] | 0.0001 | 0.0008 | yes |
| H2 paired closes gap | 16 | +36.5 | [+22.9, +49.5] | 0.0001 | 0.0008 | yes |
| H3b vision vs vision control | 16 | +25.0 | [+11.5, +38.5] | 0.0004 | 0.0024 | yes |
| H4 language_text (relearn image, measure text) | 16 | +12.1 | [+3.9, +20.8] | 0.0018 | 0.0072 | yes |
| H4 language_image (relearn text, measure image) | 15 | +15.4 | [+1.6, +30.6] | 0.0288 | 0.0576 | no |
| H4 language_paired (relearn image, measure text) | 15 | +16.6 | [+4.8, +29.0] | 0.0046 | 0.0138 | yes |
| H4 language_paired (relearn text, measure image) | 15 | +22.7 | [+10.3, +34.9] | 0.0006 | 0.0030 | yes |
| H4 vision_image (relearn text, measure image) | 12 | +10.3 | [-1.8, +22.6] | 0.1044 | 0.1044 | no |

H1 is negative when the image route loses less than the text route (supports leakage).

## Reactivation detail (H4 pairs)

| pair | unlearned AUC | scratch AUC | acquired AUC | unlearned - unrelated [CI] | half recovered within 64 steps (unl / scr) | median steps to half (unl / scr) |
|---|---|---|---|---|---|---|
| H4 language_text (relearn image, measure text) | 15.0 | 3.0 | 100.0 | +4.5 [+0.5, +8.3] | 7/16 / 4/16 | 8 / 64.0 |
| H4 language_image (relearn text, measure image) | 22.2 | 6.8 | 82.7 | +3.3 [-6.0, +12.7] | 8/15 / 5/15 | 4.0 / 32 |
| H4 language_paired (relearn image, measure text) | 21.2 | 4.6 | 100.0 | +6.7 [+1.6, +12.2] | 8/15 / 4/15 | 8.0 / 48.0 |
| H4 language_paired (relearn text, measure image) | 28.7 | 6.0 | 77.9 | +10.5 [+0.6, +21.6] | 8/15 / 3/15 | 8.0 / 32 |
| H4 vision_image (relearn text, measure image) | 13.9 | 3.6 | 85.9 | -1.0 [-15.1, +10.9] | 5/12 / 2/12 | 8 / 32.0 |

## Missing

- none

