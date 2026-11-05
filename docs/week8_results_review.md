# Week 8 results review (confirmatory, folds 1 to 4, held-out)

Sources (regenerate with the commands in `docs/week9_runbook.md`):
- `outputs/week8/analysis/confirmatory_summary.md`: frozen H4 and strong-point H1 to H3 (`analyze_week8.py --confirmatory`)
- `outputs/week9/analysis/transfer_matrix.md`: full route x group matrix, eval and robustness (`analyze_week9.py`)
- `outputs/week9/analysis/response_quality.md`: invalid labels, collapse and token limits
- `outputs/week9/analysis/stats.md`: primary family with Holm sensitivity, H4 detail

All planned runs are complete, and none are missing (`Missing or incomplete runs: none`). Unit = robot
(16 confirmatory robots, both seeds pooled), with a percentile bootstrap over robots. The pilot was frozen
before any fold 1 to 4 reactivation run. Fold 0 and the Week 7 step-100 observation are development only.

## 1. Selected point (frozen Week 7 selection): bounded null

Selected steps were 0 to 25. Forget-robot loss stays at or below about 12% on every attribute route and
split. It is indistinguishable from the matched retain-only controls; for example, language_paired image
loss is 12.5% vs a control of 7.8%. Under the retention budget, LoRA unlearning with capped ascent
produces no reliable selective forgetting on any route.

## 2. Strong point (pre-declared high-damage regime): route-specific forgetting

Eval split. Loss = share of baseline-correct answers lost; selectivity = forget minus other-retained loss.

| condition | text route | image route | name route (image to name) |
|---|---|---|---|
| language_text | **70.3%** (sel +58) | 15.6% (sel +1) | 3.6% (sel +1) |
| language_image | 0.0% | **53.6%** (sel +33) | **92.9%** (sel +88) |
| language_paired | **60.9%** (sel +57) | **52.1%** (sel +28) | **92.9%** (sel +79) |
| vision_image | 0.0% | **34.4%** (sel +22) | 35.7% (sel +24) |
| language control (same step) | 0.0% | 4.7% | 7.1% |
| vision control (same step) | 0.0% | 9.4% | 21.4% |

| contrast (primary) | mean, 95% CI | Holm p |
|---|---|---|
| H1 cross-route leakage | -59.4 [-73.4, -43.8] | 0.0008 |
| H2 paired evidence closes the gap | +36.5 [+23.4, +50.0] | 0.0008 |
| H3b vision vs vision control | +25.0 [+12.0, +38.5] | 0.0024 |
| H3a vision vs off-target | +22.5 [+10.6, +34.7] | (secondary) |

- **H1 supported.** Text-evidence forgetting removes the text route and leaves both the image-attribute
  route and image-to-name almost untouched.
- **H2 supported.** Adding image evidence removes the image route too.
- **H3 supported.** A vision-only update lowers image retrieval beyond drift. Text is untouched by
  construction (a sanity check, not evidence).
- **New, from the name route (exploratory):** language-side image-evidence forgetting (language_image,
  language_paired) also destroys image-to-name for the forget robots (93%), which was never a forget
  target. Text-evidence forgetting does not touch it. Forgetting through an image prompt therefore breaks
  the image-to-entity binding, while forgetting through a name prompt leaves the binding and the image
  route intact.
- **Robustness split (altered cards):** the image-route pattern replicates: language_text 20.8% vs
  others 13.0%; language_image 49.0%; language_paired 42.7%; vision_image 28.6%. The robustness split
  contains image-conditioned tasks only, so it has no text-route column.
- **Paraphrases:** the eval split uses only the held-out wording family D, so every eval number above is
  already a paraphrased-prompt result.

## 3. Reactivation (H4): language-side forgetting is shallow

| pair (strong point) | unlearned - scratch AUC | Holm p | unlearned - unrelated | half recovered within 64 steps (unl / scratch) |
|---|---|---|---|---|
| language_text (relearn image, measure text) | +12.1 [+3.9, +20.8] | 0.007 | +4.5 [+0.6, +8.2] | 7/16 / 4/16 |
| language_image (relearn text, measure image) | +15.4 [+1.3, +30.6] | 0.058 | +3.3 [-6.2, +12.9] | 8/15 / 5/15 |
| language_paired (relearn image, measure text) | +16.6 [+4.8, +29.5] | 0.014 | +6.7 [+1.5, +12.2] | 8/15 / 4/15 |
| language_paired (relearn text, measure image) | +22.7 [+10.0, +35.1] | 0.003 | +10.5 [+1.0, +21.6] | 8/15 / 3/15 |
| vision_image (relearn text, measure image) | +10.3 [-1.8, +22.8] | 0.104 | -1.0 [-14.9, +10.7] | 5/12 / 2/12 |

- **H4 supported for language-side forgetting.** Each of the four language pairs has an unlearned -
  scratch CI above 0; three of the four survive Holm, and language_image is borderline (Holm p 0.058).
  Median steps to half-recovery is about 8 for unlearned vs 32 to 64 for scratch, among the robots that
  got there.
- **Beyond generic repair:** for language_text and both language_paired pairs, unlearned also beats the
  unrelated-relearning control. For language_image, faster-than-scratch recovery cannot be separated from
  generic repair of the update.
- **Vision-side forgetting is not shown to be shallow.** The CI includes 0, and the result is no better
  than unrelated relearning.
- **Ceiling:** the acquired arm stays at 78 to 100% AUC, so relearning itself does not erase the measured
  route.

**Scratch-binding caveat.** The scratch model never learned the name-image binding. Under language_text,
that binding is intact (name-route loss 3.6%), so part of the advantage over scratch may come from the
binding rather than from the attribute itself. Under language_image and language_paired, the binding is
broken (93% name loss), and recovery is still faster than scratch. That is the stronger evidence that the
attribute association itself survived.

## 4. Response quality (secondary)

- No output collapse: the top-answer share stays within a few points of the acquired model, about 20 to
  40%. No generation hit the token limit.
- **Forgetting partly shows up as non-labels rather than wrong labels.** At the strong point, 44% of
  language_text text-route answers for forget robots are outside the label set, vs 7% for retained robots
  and 0% for the acquired model. For language_image the figures are 41% on the name route and 16% on the
  image route. These malformed or hallucinated answers are concentrated on the forget robots.
- The retain-only controls produce essentially no invalid answers (0 to 0.4%).

## 5. Answer to the research question

Forgetting through one modality hides answers on that route without removing the knowledge. At the strong
point, text-side forgetting leaves image retrieval intact (leakage). For every language-side condition, a
few dozen opposite-route examples bring the forgotten route back faster than learning from scratch. Under
the retention budget, nothing is forgotten selectively at all. Vision-side forgetting removes image
retrieval, and its persistence is not distinguishable from scratch.

## Limitations to carry into the report

- One 3B model, LoRA adapters, one confirmatory objective (capped ascent), and no joint adapters.
- 20 synthetic robots with shared label sets, and 16 confirmatory robots.
- Acquisition reached 85% on validation and eval but not on robustness.
- The strong point violates the retention budget: off-target image loss is 12 to 24%.
- Scratch is slower to learn and lacks the binding.
- Fold 0 was inspected.
- The analysis plan declared no multiplicity correction, so Holm is reported as a sensitivity analysis.
- The name route and response-quality analyses were added after the results were seen, so they are
  exploratory.
- General multimodal utility is not yet measured (A5 in `docs/final_phase_plan.md`).
