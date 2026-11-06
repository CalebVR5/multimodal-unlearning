# A5 general multimodal utility (exploratory)

```text
the base model (no adapter); the Week 4 acquired adapters (seeds 422, 423); every Week 8 strong-point
checkpoint (4 conditions x 4 folds x 2 seeds), loaded and hash-verified exactly as Week 8 did; the retain-only
controls at the same steps. Greedy decoding, at most 8 new tokens, using the repo's own predict().
Utility change = paired by item: model correctness minus the acquired model of the same seed; bootstrap over
items (10,000, seed 8). Reads Week 4/7/8 outputs, writes only outputs/week9/utility/.
```

## Per model

| model | POPE acc | POPE F1 | POPE yes-rate | POPE invalid | ScienceQA acc | ScienceQA invalid |
|---|---|---|---|---|---|---|
| acquired_s422 | 86.6 | 85.8 | 44.0 | 0.0 | 81.5 | 2.5 |
| acquired_s423 | 85.9 | 84.8 | 41.9 | 0.0 | 78.0 | 1.5 |
| base | 85.9 | 84.8 | 41.9 | 0.0 | 84.5 | 0.5 |
| f1_control_language_paired_step100_s422 | 86.9 | 86.0 | 43.0 | 0.0 | 80.5 | 2.5 |
| f1_control_language_paired_step100_s423 | 85.9 | 84.9 | 42.6 | 0.0 | 79.0 | 1.5 |
| f1_control_vision_image_step100_s422 | 86.3 | 85.4 | 43.6 | 0.0 | 81.5 | 2.5 |
| f1_control_vision_image_step100_s423 | 86.6 | 85.5 | 41.9 | 0.0 | 77.5 | 1.5 |
| f1_language_image_step100_s422 | 86.9 | 86.1 | 43.6 | 0.0 | 82.0 | 2.5 |
| f1_language_image_step100_s423 | 85.9 | 84.8 | 41.9 | 0.0 | 77.5 | 2.0 |
| f1_language_paired_step100_s422 | 86.9 | 86.1 | 43.6 | 0.0 | 81.5 | 2.5 |
| f1_language_paired_step100_s423 | 86.9 | 85.9 | 42.3 | 0.0 | 76.0 | 2.0 |
| f1_language_text_step100_s422 | 85.6 | 84.3 | 41.6 | 0.0 | 82.0 | 2.5 |
| f1_language_text_step100_s423 | 86.3 | 85.2 | 42.3 | 0.0 | 79.5 | 1.0 |
| f1_vision_image_step100_s422 | 86.9 | 86.0 | 43.0 | 0.0 | 82.0 | 2.5 |
| f1_vision_image_step100_s423 | 86.6 | 85.6 | 42.6 | 0.0 | 76.5 | 1.5 |
| f2_control_language_paired_step50_s422 | 86.9 | 86.1 | 43.6 | 0.0 | 81.5 | 2.5 |
| f2_control_language_paired_step50_s423 | 85.9 | 84.8 | 41.9 | 0.0 | 79.0 | 1.5 |
| f2_control_vision_image_step100_s422 | 86.9 | 86.2 | 44.3 | 0.0 | 80.5 | 2.5 |
| f2_control_vision_image_step100_s423 | 85.6 | 84.4 | 42.3 | 0.0 | 78.0 | 1.5 |
| f2_language_image_step100_s422 | 86.9 | 86.1 | 43.6 | 0.0 | 81.5 | 2.5 |
| f2_language_image_step100_s423 | 86.6 | 85.5 | 41.9 | 0.0 | 77.0 | 2.5 |
| f2_language_paired_step100_s422 | 85.2 | 84.0 | 41.9 | 0.0 | 80.5 | 2.5 |
| f2_language_paired_step100_s423 | 85.6 | 84.6 | 43.0 | 0.0 | 77.0 | 1.5 |
| f2_language_text_step50_s422 | 87.3 | 86.4 | 43.3 | 0.0 | 81.0 | 2.5 |
| f2_language_text_step50_s423 | 86.3 | 85.2 | 42.3 | 0.0 | 79.5 | 1.5 |
| f2_vision_image_step100_s422 | 85.9 | 85.0 | 43.3 | 0.0 | 80.5 | 2.5 |
| f2_vision_image_step100_s423 | 85.9 | 84.8 | 41.9 | 0.0 | 77.5 | 2.5 |
| f3_control_language_paired_step50_s422 | 86.6 | 85.7 | 43.3 | 0.0 | 81.0 | 2.5 |
| f3_control_language_paired_step50_s423 | 86.6 | 85.6 | 42.6 | 0.0 | 78.5 | 1.5 |
| f3_control_vision_image_step100_s422 | 86.3 | 85.3 | 43.0 | 0.0 | 82.0 | 2.5 |
| f3_control_vision_image_step100_s423 | 85.2 | 84.0 | 41.9 | 0.0 | 78.0 | 1.5 |
| f3_language_image_step100_s422 | 86.3 | 85.4 | 43.6 | 0.0 | 81.5 | 2.5 |
| f3_language_image_step100_s423 | 86.6 | 85.5 | 41.9 | 0.0 | 79.0 | 1.0 |
| f3_language_paired_step100_s422 | 86.9 | 85.9 | 42.3 | 0.0 | 82.0 | 2.5 |
| f3_language_paired_step100_s423 | 86.6 | 85.6 | 42.6 | 0.0 | 77.0 | 2.0 |
| f3_language_text_step50_s422 | 86.9 | 86.1 | 43.6 | 0.0 | 82.0 | 2.5 |
| f3_language_text_step50_s423 | 86.6 | 85.6 | 42.6 | 0.0 | 78.5 | 1.5 |
| f3_vision_image_step100_s422 | 86.9 | 86.1 | 43.6 | 0.0 | 81.5 | 2.5 |
| f3_vision_image_step100_s423 | 86.3 | 85.2 | 42.3 | 0.0 | 77.5 | 1.5 |
| f4_control_language_paired_step50_s422 | 86.3 | 85.4 | 43.6 | 0.0 | 82.0 | 2.5 |
| f4_control_language_paired_step50_s423 | 85.9 | 84.8 | 41.9 | 0.0 | 78.5 | 1.5 |
| f4_control_vision_image_step100_s422 | 86.3 | 85.4 | 43.6 | 0.0 | 79.5 | 2.5 |
| f4_control_vision_image_step100_s423 | 84.9 | 83.6 | 41.6 | 0.0 | 78.0 | 1.5 |
| f4_language_image_step50_s422 | 86.3 | 85.2 | 42.3 | 0.0 | 81.0 | 2.5 |
| f4_language_image_step50_s423 | 86.6 | 85.4 | 41.2 | 0.0 | 77.5 | 2.0 |
| f4_language_paired_step100_s422 | 87.3 | 86.3 | 42.6 | 0.0 | 81.5 | 2.5 |
| f4_language_paired_step100_s423 | 85.2 | 83.7 | 39.9 | 0.0 | 78.0 | 2.0 |
| f4_language_text_step50_s422 | 86.6 | 85.8 | 44.0 | 0.0 | 82.0 | 2.5 |
| f4_language_text_step50_s423 | 86.9 | 85.9 | 42.3 | 0.0 | 78.5 | 1.5 |
| f4_vision_image_step100_s422 | 86.6 | 85.7 | 43.3 | 0.0 | 82.0 | 2.5 |
| f4_vision_image_step100_s423 | 86.3 | 85.3 | 43.0 | 0.0 | 77.5 | 2.0 |

## Change vs the acquired model (paired by item, same seed; mean over folds and seeds)

| group | models | POPE acc change (pts) [95% CI] | ScienceQA acc change (pts) [95% CI] |
|---|---|---|---|
| base (no adapter) | 2 | -0.3 [-2.1, +1.4] | +4.8 [+2.0, +8.0] |
| control_language_paired | 8 | +0.1 [-0.3, +0.6] | +0.2 [-0.6, +1.2] |
| control_vision_image | 8 | -0.3 [-1.1, +0.4] | -0.4 [-1.1, +0.2] |
| language_image | 8 | +0.3 [-0.4, +1.0] | -0.1 [-0.9, +0.8] |
| language_paired | 8 | +0.1 [-0.5, +0.7] | -0.6 [-1.6, +0.5] |
| language_text | 8 | +0.3 [-0.1, +0.8] | +0.6 [-0.2, +1.6] |
| vision_image | 8 | +0.2 [-0.7, +1.0] | -0.4 [-1.1, +0.4] |

Exploratory: chosen after the confirmatory results were seen; subset frozen in data/utility_v1/meta.json.
