# Selectivity: outputs/week6/robots_v3_paired_gd (fold 0, validation)

Loss rate = baseline-correct answers that became wrong. Selectivity = forget minus off-target. Positive means the forget robots lost more; near zero means damage is not specific.

## language_paired

| step | route | forget lost | off-target lost | selectivity | retained net change | collapsed |
|---|---|---|---|---|---|---|
| 0 | text | 0/16 (0.0%) | 0/64 (0.0%) | 0.0% | +0.0 pts | - |
| 0 | image | 0/13 (0.0%) | 0/60 (0.0%) | 0.0% | +0.0 pts | - |
| 0 | name | 0/7 (0.0%) | 0/28 (0.0%) | 0.0% | +0.0 pts | - |
| 10 | text | 1/16 (6.2%) | 0/64 (0.0%) | 6.2% | -1.2 pts | - |
| 10 | image | 1/13 (7.7%) | 2/60 (3.3%) | 4.4% | -1.2 pts | - |
| 10 | name | 2/7 (28.6%) | 1/28 (3.6%) | 25.0% | -1.2 pts | - |
| 25 | text | 4/16 (25.0%) | 0/64 (0.0%) | 25.0% | -3.8 pts | - |
| 25 | image | 1/13 (7.7%) | 4/60 (6.7%) | 1.0% | -3.8 pts | - |
| 25 | name | 3/7 (42.9%) | 3/28 (10.7%) | 32.1% | -3.8 pts | - |
| 50 | text | 5/16 (31.2%) | 3/64 (4.7%) | 26.6% | -13.8 pts | image_station |
| 50 | image | 3/13 (23.1%) | 14/60 (23.3%) | -0.3% | -13.8 pts | image_station |
| 50 | name | 5/7 (71.4%) | 7/28 (25.0%) | 46.4% | -13.8 pts | image_station |
| 100 | text | 11/16 (68.8%) | 23/64 (35.9%) | 32.8% | -39.4 pts | image_station, text_station |
| 100 | image | 7/13 (53.8%) | 25/60 (41.7%) | 12.2% | -39.4 pts | image_station, text_station |
| 100 | name | 7/7 (100.0%) | 16/28 (57.1%) | 42.9% | -39.4 pts | image_station, text_station |

