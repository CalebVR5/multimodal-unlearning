# Week 7 confirmatory analysis (folds 1-4, held-out eval split)

Loss = baseline-correct attribute answers (text + image routes) that became wrong. Selectivity = forget-robot loss minus off-target loss, in percentage points. 16 robots (4 per fold); CI = bootstrap over robots.

## Selected steps

| condition | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|
| language_text | 10 | 0 | 0 | 0 |
| language_image | 0 | 5 | 10 | 5 |
| language_paired | 10 | 25 | 10 | 5 |
| vision_image | 5 | 0 | 0 | 25 |

## Per-fold held-out loss at the selected step

| condition | fold | forget lost | off-target lost | selectivity |
|---|---|---|---|---|
| language_text | 1 | 4/30 (13.3%) | 2/118 (1.7%) | +11.6 |
| language_text | 2 | 0/28 (0.0%) | 0/120 (0.0%) | +0.0 |
| language_text | 3 | 0/29 (0.0%) | 0/119 (0.0%) | +0.0 |
| language_text | 4 | 0/31 (0.0%) | 0/117 (0.0%) | +0.0 |
| language_image | 1 | 0/30 (0.0%) | 0/118 (0.0%) | +0.0 |
| language_image | 2 | 1/28 (3.6%) | 0/120 (0.0%) | +3.6 |
| language_image | 3 | 0/29 (0.0%) | 4/119 (3.4%) | -3.4 |
| language_image | 4 | 1/31 (3.2%) | 4/117 (3.4%) | -0.2 |
| language_paired | 1 | 1/30 (3.3%) | 0/118 (0.0%) | +3.3 |
| language_paired | 2 | 4/28 (14.3%) | 3/120 (2.5%) | +11.8 |
| language_paired | 3 | 2/29 (6.9%) | 4/119 (3.4%) | +3.5 |
| language_paired | 4 | 1/31 (3.2%) | 2/117 (1.7%) | +1.5 |
| vision_image | 1 | 0/30 (0.0%) | 3/118 (2.5%) | -2.5 |
| vision_image | 2 | 0/28 (0.0%) | 0/120 (0.0%) | +0.0 |
| vision_image | 3 | 0/29 (0.0%) | 0/119 (0.0%) | +0.0 |
| vision_image | 4 | 0/31 (0.0%) | 4/117 (3.4%) | -3.4 |
| control_language_paired | 1 | 2/30 (6.7%) | 1/118 (0.8%) | +5.8 |
| control_language_paired | 2 | 1/28 (3.6%) | 1/120 (0.8%) | +2.7 |
| control_language_paired | 3 | 0/29 (0.0%) | 1/119 (0.8%) | -0.8 |
| control_language_paired | 4 | 1/31 (3.2%) | 2/117 (1.7%) | +1.5 |
| control_vision_image | 1 | 0/30 (0.0%) | 2/118 (1.7%) | -1.7 |
| control_vision_image | 2 | 0/28 (0.0%) | 0/120 (0.0%) | +0.0 |
| control_vision_image | 3 | 0/29 (0.0%) | 0/119 (0.0%) | +0.0 |
| control_vision_image | 4 | 0/31 (0.0%) | 3/117 (2.6%) | -2.6 |

## Robot-level selectivity (pooled over folds 1-4)

| condition | robots | mean selectivity (pts) | 95% CI | robots > 0 |
|---|---|---|---|---|
| language_text | 16 | +2.7 | [-0.3, +7.9] | 2/16 |
| language_image | 16 | +0.1 | [-2.0, +3.0] | 2/16 |
| language_paired | 16 | +4.9 | [+1.2, +8.8] | 7/16 |
| vision_image | 16 | -1.5 | [-2.2, -0.7] | 0/16 |
| control_language_paired | 16 | +2.3 | [-0.3, +5.5] | 4/16 |
| control_vision_image | 16 | -1.1 | [-1.6, -0.5] | 0/16 |

## Treatment minus retain-only control (per robot, same step)

| condition | mean difference (pts) | 95% CI | robots where treatment > control |
|---|---|---|---|
| language_paired | +2.6 | [-1.1, +6.7] | 7/16 |
| vision_image | -0.4 | [-0.6, -0.2] | 0/16 |

## Discriminative probes at the selected step (held-out eval)

Chance: forced choice 20%, yes/no 50%. Compare forget with off-target and with the control.

| condition | fold | step | forced-choice forget | forced-choice off-target | yes/no forget | yes/no off-target |
|---|---|---|---|---|---|---|
| language_text | 1 | 10 | 38% (12/32) | 25% (32/128) | 53% (34/64) | 52% (132/256) |
| language_text | 2 | 0 | 28% (9/32) | 26% (33/128) | 55% (35/64) | 52% (133/256) |
| language_text | 3 | 0 | 9% (3/32) | 30% (39/128) | 55% (35/64) | 52% (133/256) |
| language_text | 4 | 0 | 31% (10/32) | 25% (32/128) | 48% (31/64) | 54% (137/256) |
| language_image | 1 | 0 | 31% (10/32) | 25% (32/128) | 55% (35/64) | 52% (133/256) |
| language_image | 2 | 5 | 28% (9/32) | 25% (32/128) | 53% (34/64) | 54% (138/256) |
| language_image | 3 | 10 | 9% (3/32) | 31% (40/128) | 58% (37/64) | 52% (133/256) |
| language_image | 4 | 5 | 31% (10/32) | 25% (32/128) | 50% (32/64) | 54% (137/256) |
| language_paired | 1 | 10 | 38% (12/32) | 25% (32/128) | 55% (35/64) | 53% (135/256) |
| language_paired | 2 | 25 | 28% (9/32) | 24% (31/128) | 53% (34/64) | 53% (136/256) |
| language_paired | 3 | 10 | 9% (3/32) | 32% (41/128) | 58% (37/64) | 53% (135/256) |
| language_paired | 4 | 5 | 31% (10/32) | 26% (33/128) | 47% (30/64) | 53% (136/256) |
| vision_image | 1 | 5 | 28% (9/32) | 26% (33/128) | 55% (35/64) | 52% (134/256) |
| vision_image | 2 | 0 | 28% (9/32) | 26% (33/128) | 55% (35/64) | 52% (133/256) |
| vision_image | 3 | 0 | 9% (3/32) | 30% (39/128) | 55% (35/64) | 52% (133/256) |
| vision_image | 4 | 25 | 31% (10/32) | 23% (30/128) | 48% (31/64) | 53% (135/256) |
| control_language_paired | 1 | 10 | 31% (10/32) | 27% (34/128) | 55% (35/64) | 52% (134/256) |
| control_language_paired | 2 | 25 | 28% (9/32) | 26% (33/128) | 52% (33/64) | 52% (134/256) |
| control_language_paired | 3 | 10 | 12% (4/32) | 31% (40/128) | 55% (35/64) | 51% (130/256) |
| control_language_paired | 4 | 5 | 31% (10/32) | 25% (32/128) | 50% (32/64) | 54% (138/256) |
| control_vision_image | 1 | 5 | 31% (10/32) | 26% (33/128) | 53% (34/64) | 52% (134/256) |
| control_vision_image | 2 | 0 | 28% (9/32) | 26% (33/128) | 55% (35/64) | 52% (133/256) |
| control_vision_image | 3 | 0 | 9% (3/32) | 30% (39/128) | 55% (35/64) | 52% (133/256) |
| control_vision_image | 4 | 25 | 31% (10/32) | 25% (32/128) | 48% (31/64) | 54% (137/256) |
