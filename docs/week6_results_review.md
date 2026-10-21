# Week 6 results review

Scope: fold 0 (the original forget group), validation split, both seeds (422, 423), Qwen2.5-VL-3B-Instruct with LoRA, gradient-difference unlearning. Numbers below come from `outputs/week6/` and `outputs/week7/selectivity/` (regenerate with `scripts/report_selectivity.py`).

## What happened

1. **Paired input barely changes the picture.** The language-paired run selected step 10, where forgetting is nonzero but tiny (text route 1/16 lost, image route 1/13, name route 2/7).
2. **Step 25 was a near miss.** Forgetting grows (text 4/16 lost) but the checkpoint was rejected by the retained per-task cap. The cap includes `image_to_name`, which is not part of the forgetting criterion; retained tasks have 16 questions, so a single flip is 6.25 points.
3. **Damage is not specific once it gets large.** From step 50 the off-target loss rate matches the forget loss rate on the image route (23.1% vs 23.3%), and at step 100 off-target loss is 35.9% (text) and 41.7% (image) with retained accuracy down 39 points. Only the text route at steps 10-25 is clearly selective (25.0% vs 0.0% at step 25).
4. **Collapse.** From step 50 the image and station outputs collapse onto a single label (top share above 50%), i.e. a label attractor rather than forgetting of specific robots.
5. **Unbounded ascent runs away.** The forget cross-entropy keeps climbing while the retain term cannot keep up, which is why bounded objectives are the Week 7 default.

## Consequences for Week 7

- Selection should reward selectivity (forget loss minus off-target loss), and the retain cap should be scoped to attribute tasks (`task_scope: attributes`), with `image_to_name` reported but not gating.
- Test bounded forget objectives (capped ascent, NPO) and a lower learning rate, each with a retain-only control so that damage caused by the retain/descent term alone is separated from unlearning.
- Add discriminative probes (forced choice, 20% chance; yes/no, 50% chance) to distinguish suppression of the generated answer from removal of the fact.
- Development happens on fold 0 only. Folds 1-4 stay untouched until the configuration is frozen (Gate 2).
