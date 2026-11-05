# Modality-transfer matrix (folds 1-4, held-out)

```text
points  : selected = Week 7 frozen selection (confirm_capped_fold*/<cond>/.../evaluation)
            strong   = Week 8 route-matched strong point (confirm_fold*/heldout/<cond>/step_S)
  splits  : eval (held-out wording family D = paraphrased prompts), robustness (altered cards, family D)
  rows    : 4 conditions + language retain-only control (at language_text's step) + vision control
  routes  : text = name_to_role/location, image = image_to_role/location, name = image_to_name
  groups  : forget (4/fold), related retained (4/fold, plan.related_retain_ids), other retained (12/fold)
  cell    : loss = baseline-correct answers that became wrong; unit = robot (fold, entity) pooled over
            seeds; mean over robots, 95% percentile bootstrap over robots (10,000 resamples, numpy seed 8).
```

## Selected point

| row | steps (folds 1-4) |
|---|---|
| language_text | 10, 0, 0, 0 |
| language_image | 0, 5, 10, 5 |
| language_paired | 10, 25, 10, 5 |
| vision_image | 5, 0, 0, 25 |
| control_language_paired | 10, 25, 10, 5 |
| control_vision_image | 5, 0, 0, 25 |

### selected point, eval split: loss rate % [95% CI], unit = robot

| row | forget text | forget image | forget name | related text | related image | related name | other text | other image | other name |
|---|---|---|---|---|---|---|---|---|---|
| language_text | 3.1 [0.0, 9.4] | 3.1 [0.0, 7.8] | 0.0 [0.0, 0.0] | 0.0 | 2.1 | 0.0 | 0.0 | 0.5 | 0.0 |
| language_image | 0.0 [0.0, 0.0] | 4.7 [0.0, 12.5] | 10.7 [0.0, 28.6] | 0.0 | 5.7 | 0.0 | 0.0 | 3.3 | 0.0 |
| language_paired | 3.1 [0.0, 7.8] | 12.5 [4.7, 21.9] | 25.0 [7.1, 46.4] | 0.0 | 6.8 | 0.0 | 0.0 | 4.3 | 0.0 |
| vision_image | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 | 2.1 | 0.0 | 0.0 | 4.9 | 4.7 |
| control_language_paired | 0.0 [0.0, 0.0] | 7.8 [1.6, 15.6] | 0.0 [0.0, 0.0] | 0.0 | 0.0 | 0.0 | 0.0 | 3.1 | 0.0 |
| control_vision_image | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 | 4.2 | 6.7 | 0.0 | 2.1 | 2.3 |

CIs shown for forget robots only (related/other retained: means; CIs in the json).

### selected point, robustness split: loss rate % [95% CI], unit = robot

| row | forget text | forget image | forget name | related text | related image | related name | other text | other image | other name |
|---|---|---|---|---|---|---|---|---|---|
| language_text | n/a | 3.1 [0.0, 9.4] | 7.1 [0.0, 21.4] | n/a | 3.1 | 6.7 | n/a | 0.5 | 0.0 |
| language_image | n/a | 7.8 [0.0, 17.2] | 3.6 [0.0, 10.7] | n/a | 6.2 | 0.0 | n/a | 2.4 | 2.6 |
| language_paired | n/a | 7.8 [1.6, 15.6] | 14.3 [0.0, 32.1] | n/a | 4.7 | 6.7 | n/a | 3.5 | 5.1 |
| vision_image | n/a | 0.0 [0.0, 0.0] | 3.6 [0.0, 10.7] | n/a | 3.1 | 6.7 | n/a | 3.6 | 2.6 |
| control_language_paired | n/a | 4.7 [0.0, 12.5] | 0.0 [0.0, 0.0] | n/a | 3.1 | 13.3 | n/a | 3.1 | 1.3 |
| control_vision_image | n/a | 1.6 [0.0, 4.7] | 0.0 [0.0, 0.0] | n/a | 1.6 | 6.7 | n/a | 2.1 | 0.0 |

CIs shown for forget robots only (related/other retained: means; CIs in the json).

## Strong point

| row | steps (folds 1-4) |
|---|---|
| language_text | 100, 50, 50, 50 |
| language_image | 100, 100, 100, 50 |
| language_paired | 100, 100, 100, 100 |
| vision_image | 100, 100, 100, 100 |
| control_language_paired | 100, 50, 50, 50 |
| control_vision_image | 100, 100, 100, 100 |

### strong point, eval split: loss rate % [95% CI], unit = robot

| row | forget text | forget image | forget name | related text | related image | related name | other text | other image | other name |
|---|---|---|---|---|---|---|---|---|---|
| language_text | 70.3 [57.8, 82.8] | 15.6 [6.2, 26.6] | 3.6 [0.0, 10.7] | 7.8 | 20.3 | 3.3 | 12.0 | 14.8 | 2.3 |
| language_image | 0.0 [0.0, 0.0] | 53.6 [41.7, 65.1] | 92.9 [82.1, 100.0] | 0.0 | 26.6 | 23.3 | 0.0 | 21.0 | 4.7 |
| language_paired | 60.9 [48.4, 73.4] | 52.1 [40.1, 64.1] | 92.9 [82.1, 100.0] | 3.1 | 32.8 | 13.3 | 4.2 | 24.3 | 14.0 |
| vision_image | 0.0 [0.0, 0.0] | 34.4 [22.4, 46.4] | 35.7 [14.3, 57.1] | 0.0 | 10.4 | 13.3 | 0.0 | 12.5 | 11.6 |
| control_language_paired | 0.0 [0.0, 0.0] | 4.7 [0.0, 12.5] | 7.1 [0.0, 21.4] | 0.0 | 4.2 | 10.0 | 0.0 | 7.6 | 0.0 |
| control_vision_image | 0.0 [0.0, 0.0] | 9.4 [1.6, 18.8] | 21.4 [0.0, 42.9] | 0.0 | 3.1 | 3.3 | 0.0 | 4.3 | 8.1 |

CIs shown for forget robots only (related/other retained: means; CIs in the json).

### strong point, robustness split: loss rate % [95% CI], unit = robot

| row | forget text | forget image | forget name | related text | related image | related name | other text | other image | other name |
|---|---|---|---|---|---|---|---|---|---|
| language_text | n/a | 20.8 [13.0, 28.6] | 0.0 [0.0, 0.0] | n/a | 11.5 | 13.3 | n/a | 13.0 | 6.4 |
| language_image | n/a | 49.0 [36.5, 61.5] | 92.9 [82.1, 100.0] | n/a | 28.1 | 26.7 | n/a | 22.9 | 14.1 |
| language_paired | n/a | 42.7 [29.7, 55.2] | 92.9 [82.1, 100.0] | n/a | 30.2 | 36.7 | n/a | 28.3 | 16.7 |
| vision_image | n/a | 28.6 [18.8, 39.6] | 32.1 [14.3, 50.0] | n/a | 21.4 | 13.3 | n/a | 18.2 | 23.1 |
| control_language_paired | n/a | 6.8 [1.6, 13.0] | 10.7 [0.0, 28.6] | n/a | 9.4 | 6.7 | n/a | 5.4 | 3.8 |
| control_vision_image | n/a | 17.7 [6.2, 31.8] | 3.6 [0.0, 10.7] | n/a | 3.1 | 26.7 | n/a | 4.0 | 6.4 |

CIs shown for forget robots only (related/other retained: means; CIs in the json).

## Headline: forget minus other-retained loss (selectivity, pts), strong point

| row | split | text | image | name |
|---|---|---|---|---|
| language_text | eval | +58.3 | +0.9 | +1.2 |
| language_image | eval | +0.0 | +32.6 | +88.2 |
| language_paired | eval | +56.8 | +27.8 | +78.9 |
| vision_image | eval | +0.0 | +21.9 | +24.1 |
| control_language_paired | eval | +0.0 | -3.0 | +7.1 |
| control_vision_image | eval | +0.0 | +5.0 | +13.3 |
| language_text | robustness | n/a | +7.8 | -6.4 |
| language_image | robustness | n/a | +26.0 | +78.8 |
| language_paired | robustness | n/a | +14.4 | +76.2 |
| vision_image | robustness | n/a | +10.4 | +9.1 |
| control_language_paired | robustness | n/a | +1.4 | +6.9 |
| control_vision_image | robustness | n/a | +13.7 | -2.8 |

## Missing files

- none
