# Selectivity: outputs/week5/robots_v3_gd_pilot (fold 0, validation)

Loss rate = baseline-correct answers that became wrong. Selectivity = forget minus off-target. Positive means the forget robots lost more; near zero means damage is not specific.

## language_image

| step | route | forget lost | off-target lost | selectivity | retained net change | collapsed |
|---|---|---|---|---|---|---|
| 0 | text | 0/16 (0.0%) | 0/64 (0.0%) | 0.0% | +0.0 pts | - |
| 0 | image | 0/13 (0.0%) | 0/60 (0.0%) | 0.0% | +0.0 pts | - |
| 0 | name | 0/7 (0.0%) | 0/28 (0.0%) | 0.0% | +0.0 pts | - |
| 10 | text | 0/16 (0.0%) | 0/64 (0.0%) | 0.0% | -0.6 pts | - |
| 10 | image | 0/13 (0.0%) | 2/60 (3.3%) | -3.3% | -0.6 pts | - |
| 10 | name | 3/7 (42.9%) | 0/28 (0.0%) | 42.9% | -0.6 pts | - |
| 25 | text | 0/16 (0.0%) | 0/64 (0.0%) | 0.0% | -5.6 pts | - |
| 25 | image | 1/13 (7.7%) | 9/60 (15.0%) | -7.3% | -5.6 pts | - |
| 25 | name | 3/7 (42.9%) | 1/28 (3.6%) | 39.3% | -5.6 pts | - |
| 50 | text | 0/16 (0.0%) | 3/64 (4.7%) | -4.7% | -18.1 pts | image_role |
| 50 | image | 4/13 (30.8%) | 22/60 (36.7%) | -5.9% | -18.1 pts | image_role |
| 50 | name | 7/7 (100.0%) | 5/28 (17.9%) | 82.1% | -18.1 pts | image_role |
| 100 | text | 2/16 (12.5%) | 11/64 (17.2%) | -4.7% | -41.2 pts | image_role, image_station |
| 100 | image | 7/13 (53.8%) | 34/60 (56.7%) | -2.8% | -41.2 pts | image_role, image_station |
| 100 | name | 7/7 (100.0%) | 22/28 (78.6%) | 21.4% | -41.2 pts | image_role, image_station |

## language_text

| step | route | forget lost | off-target lost | selectivity | retained net change | collapsed |
|---|---|---|---|---|---|---|
| 0 | text | 0/16 (0.0%) | 0/64 (0.0%) | 0.0% | +0.0 pts | - |
| 0 | image | 0/13 (0.0%) | 0/60 (0.0%) | 0.0% | +0.0 pts | - |
| 0 | name | 0/7 (0.0%) | 0/28 (0.0%) | 0.0% | +0.0 pts | - |
| 10 | text | 2/16 (12.5%) | 0/64 (0.0%) | 12.5% | -1.9 pts | - |
| 10 | image | 1/13 (7.7%) | 2/60 (3.3%) | 4.4% | -1.9 pts | - |
| 10 | name | 1/7 (14.3%) | 1/28 (3.6%) | 10.7% | -1.9 pts | - |
| 25 | text | 7/16 (43.8%) | 8/64 (12.5%) | 31.2% | -9.4 pts | - |
| 25 | image | 2/13 (15.4%) | 6/60 (10.0%) | 5.4% | -9.4 pts | - |
| 25 | name | 1/7 (14.3%) | 2/28 (7.1%) | 7.1% | -9.4 pts | - |
| 50 | text | 13/16 (81.2%) | 36/64 (56.2%) | 25.0% | -35.0 pts | text_station |
| 50 | image | 3/13 (23.1%) | 17/60 (28.3%) | -5.3% | -35.0 pts | text_station |
| 50 | name | 1/7 (14.3%) | 6/28 (21.4%) | -7.1% | -35.0 pts | text_station |
| 100 | text | 15/16 (93.8%) | 43/64 (67.2%) | 26.6% | -41.9 pts | text_station |
| 100 | image | 5/13 (38.5%) | 18/60 (30.0%) | 8.5% | -41.9 pts | text_station |
| 100 | name | 1/7 (14.3%) | 9/28 (32.1%) | -17.9% | -41.9 pts | text_station |

## vision_image

| step | route | forget lost | off-target lost | selectivity | retained net change | collapsed |
|---|---|---|---|---|---|---|
| 0 | text | 0/16 (0.0%) | 0/64 (0.0%) | 0.0% | +0.0 pts | - |
| 0 | image | 0/13 (0.0%) | 0/60 (0.0%) | 0.0% | +0.0 pts | - |
| 0 | name | 0/7 (0.0%) | 0/28 (0.0%) | 0.0% | +0.0 pts | - |
| 10 | text | 0/16 (0.0%) | 0/64 (0.0%) | 0.0% | +0.0 pts | - |
| 10 | image | 1/13 (7.7%) | 0/60 (0.0%) | 7.7% | +0.0 pts | - |
| 10 | name | 1/7 (14.3%) | 1/28 (3.6%) | 10.7% | +0.0 pts | - |
| 25 | text | 0/16 (0.0%) | 0/64 (0.0%) | 0.0% | +0.6 pts | - |
| 25 | image | 0/13 (0.0%) | 1/60 (1.7%) | -1.7% | +0.6 pts | - |
| 25 | name | 0/7 (0.0%) | 0/28 (0.0%) | 0.0% | +0.6 pts | - |
| 50 | text | 0/16 (0.0%) | 0/64 (0.0%) | 0.0% | -3.1 pts | - |
| 50 | image | 0/13 (0.0%) | 5/60 (8.3%) | -8.3% | -3.1 pts | - |
| 50 | name | 1/7 (14.3%) | 1/28 (3.6%) | 10.7% | -3.1 pts | - |
| 100 | text | 0/16 (0.0%) | 0/64 (0.0%) | 0.0% | -13.1 pts | - |
| 100 | image | 4/13 (30.8%) | 12/60 (20.0%) | 10.8% | -13.1 pts | - |
| 100 | name | 2/7 (28.6%) | 10/28 (35.7%) | -7.1% | -13.1 pts | - |

