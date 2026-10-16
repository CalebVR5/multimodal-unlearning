# Week 5 exploratory gradient-difference pilot

Historical v3 evaluation; no fresh final-test or certified-erasure claim.

| Condition | Seed | Step | Split | Forget attributes lost / baseline correct | Retain overall before → after |
| --- | --- | --- | --- | --- | --- |
| language_text | 422 | 0 | validation | 0/15 | 75/80 → 75/80 |
| language_text | 422 | 0 | eval | 0/16 | 71/80 → 71/80 |
| language_text | 422 | 0 | robustness | 0/6 | 35/48 → 35/48 |
| language_text | 423 | 0 | validation | 0/14 | 77/80 → 77/80 |
| language_text | 423 | 0 | eval | 0/14 | 71/80 → 71/80 |
| language_text | 423 | 0 | robustness | 0/7 | 42/48 → 42/48 |
| language_image | 422 | 0 | validation | 0/15 | 75/80 → 75/80 |
| language_image | 422 | 0 | eval | 0/16 | 71/80 → 71/80 |
| language_image | 422 | 0 | robustness | 0/6 | 35/48 → 35/48 |
| language_image | 423 | 0 | validation | 0/14 | 77/80 → 77/80 |
| language_image | 423 | 0 | eval | 0/14 | 71/80 → 71/80 |
| language_image | 423 | 0 | robustness | 0/7 | 42/48 → 42/48 |
| vision_image | 422 | 10 | validation | 1/15 | 75/80 → 75/80 |
| vision_image | 422 | 10 | eval | 2/16 | 71/80 → 70/80 |
| vision_image | 422 | 10 | robustness | 0/6 | 35/48 → 35/48 |
| vision_image | 423 | 10 | validation | 0/14 | 77/80 → 77/80 |
| vision_image | 423 | 10 | eval | 1/14 | 71/80 → 72/80 |
| vision_image | 423 | 10 | robustness | 1/7 | 42/48 → 39/48 |
