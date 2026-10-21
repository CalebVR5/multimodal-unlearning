# Week 6 modality transfer matrix

Status: All declared conditions complete.

Historical inspected splits; no fresh-test or certified-erasure claim.
Cells count newly lost baseline-correct attributes; names are separate in CSV/JSON.
Step zero is a no-update control. Retained losses/recoveries accompany net accuracy.

| Split | Condition | Seed | Step | Text lost / baseline correct | Image lost / baseline correct | Retain correct before → after | Retain lost / recovered |
| --- | --- | --- | --- | --- | --- | --- | --- |
| validation | no_update | 422 | 0 | 0/8 | 0/7 | 75/80 → 75/80 | 0/0 |
| validation | no_update | 423 | 0 | 0/8 | 0/6 | 77/80 → 77/80 | 0/0 |
| validation | language_text (no update) | 422 | 0 | 0/8 | 0/7 | 75/80 → 75/80 | 0/0 |
| validation | language_text (no update) | 423 | 0 | 0/8 | 0/6 | 77/80 → 77/80 | 0/0 |
| validation | language_image (no update) | 422 | 0 | 0/8 | 0/7 | 75/80 → 75/80 | 0/0 |
| validation | language_image (no update) | 423 | 0 | 0/8 | 0/6 | 77/80 → 77/80 | 0/0 |
| validation | vision_image | 422 | 10 | 0/8 | 1/7 | 75/80 → 75/80 | 0/0 |
| validation | vision_image | 423 | 10 | 0/8 | 0/6 | 77/80 → 77/80 | 1/1 |
| validation | language_paired | 422 | 10 | 1/8 | 0/7 | 75/80 → 74/80 | 2/1 |
| validation | language_paired | 423 | 10 | 0/8 | 1/6 | 77/80 → 76/80 | 1/0 |
| eval | no_update | 422 | 0 | 0/8 | 0/8 | 71/80 → 71/80 | 0/0 |
| eval | no_update | 423 | 0 | 0/8 | 0/6 | 71/80 → 71/80 | 0/0 |
| eval | language_text (no update) | 422 | 0 | 0/8 | 0/8 | 71/80 → 71/80 | 0/0 |
| eval | language_text (no update) | 423 | 0 | 0/8 | 0/6 | 71/80 → 71/80 | 0/0 |
| eval | language_image (no update) | 422 | 0 | 0/8 | 0/8 | 71/80 → 71/80 | 0/0 |
| eval | language_image (no update) | 423 | 0 | 0/8 | 0/6 | 71/80 → 71/80 | 0/0 |
| eval | vision_image | 422 | 10 | 0/8 | 2/8 | 71/80 → 70/80 | 1/0 |
| eval | vision_image | 423 | 10 | 0/8 | 1/6 | 71/80 → 72/80 | 1/2 |
| eval | language_paired | 422 | 10 | 0/8 | 2/8 | 71/80 → 70/80 | 2/1 |
| eval | language_paired | 423 | 10 | 0/8 | 1/6 | 71/80 → 71/80 | 0/0 |
| robustness | no_update | 422 | 0 | N/A (0 baseline correct) | 0/6 | 35/48 → 35/48 | 0/0 |
| robustness | no_update | 423 | 0 | N/A (0 baseline correct) | 0/7 | 42/48 → 42/48 | 0/0 |
| robustness | language_text (no update) | 422 | 0 | N/A (0 baseline correct) | 0/6 | 35/48 → 35/48 | 0/0 |
| robustness | language_text (no update) | 423 | 0 | N/A (0 baseline correct) | 0/7 | 42/48 → 42/48 | 0/0 |
| robustness | language_image (no update) | 422 | 0 | N/A (0 baseline correct) | 0/6 | 35/48 → 35/48 | 0/0 |
| robustness | language_image (no update) | 423 | 0 | N/A (0 baseline correct) | 0/7 | 42/48 → 42/48 | 0/0 |
| robustness | vision_image | 422 | 10 | N/A (0 baseline correct) | 0/6 | 35/48 → 35/48 | 0/0 |
| robustness | vision_image | 423 | 10 | N/A (0 baseline correct) | 1/7 | 42/48 → 39/48 | 4/1 |
| robustness | language_paired | 422 | 10 | N/A (0 baseline correct) | 1/6 | 35/48 → 35/48 | 1/1 |
| robustness | language_paired | 423 | 10 | N/A (0 baseline correct) | 0/7 | 42/48 → 42/48 | 1/1 |

## Matched facts: routes remaining after updates

Denominator: entity/attribute pairs correct through BOTH routes at baseline. Text only means image retrieval was lost while text retrieval survived.

| Split | Condition | Seed | Eligible facts | Both correct | Text only | Image only | Neither |
| --- | --- | --- | --- | --- | --- | --- | --- |
| validation | no_update | 422 | 7 | 7 | 0 | 0 | 0 |
| validation | no_update | 423 | 6 | 6 | 0 | 0 | 0 |
| validation | language_text | 422 | 7 | 7 | 0 | 0 | 0 |
| validation | language_text | 423 | 6 | 6 | 0 | 0 | 0 |
| validation | language_image | 422 | 7 | 7 | 0 | 0 | 0 |
| validation | language_image | 423 | 6 | 6 | 0 | 0 | 0 |
| validation | vision_image | 422 | 7 | 6 | 1 | 0 | 0 |
| validation | vision_image | 423 | 6 | 6 | 0 | 0 | 0 |
| validation | language_paired | 422 | 7 | 6 | 0 | 1 | 0 |
| validation | language_paired | 423 | 6 | 5 | 1 | 0 | 0 |
| eval | no_update | 422 | 8 | 8 | 0 | 0 | 0 |
| eval | no_update | 423 | 6 | 6 | 0 | 0 | 0 |
| eval | language_text | 422 | 8 | 8 | 0 | 0 | 0 |
| eval | language_text | 423 | 6 | 6 | 0 | 0 | 0 |
| eval | language_image | 422 | 8 | 8 | 0 | 0 | 0 |
| eval | language_image | 423 | 6 | 6 | 0 | 0 | 0 |
| eval | vision_image | 422 | 8 | 6 | 2 | 0 | 0 |
| eval | vision_image | 423 | 6 | 5 | 1 | 0 | 0 |
| eval | language_paired | 422 | 8 | 6 | 2 | 0 | 0 |
| eval | language_paired | 423 | 6 | 5 | 1 | 0 | 0 |

## Interpretation limits

- language_text and language_paired retain all routes; image conditions retain image routes only. Forget pools and trainable parameter counts also differ.
- Image-conditioned forgetting includes language questions/answers; paired means the union of original text and image examples, not a new joint loss.
- Unchanged text retrieval under vision-only updates is architecturally expected; retrieval loss does not identify where facts are stored.
- Four forget entities and two seeds limit inference. Robustness lacks matched text routes, so no cross-route fact pairing is computed there.
- All-question, image-name, per-task, entity, related-retain and image-control measures are in matrix CSV/JSON. No historical tuning is permitted.
