# Cross-Modal Residual Knowledge After Vision-Language Model Unlearning

**A controlled study of modality-specific forgetting and reactivation**

CSC 422 research project, November 2026

> Every number in this report comes from a file in `outputs/`, named under each table, and all of them
> regenerate with one command (see Reproducibility).

---

## Abstract

Unlearning evaluations for vision-language models (VLMs) usually test forgetting with the same kind of
prompt that was used to forget. That can show that an answer has been suppressed, but not that the
knowledge is gone. We built a controlled benchmark of 20 synthetic robots, each with a picture card, a
name, a role and a station. We taught the associations to Qwen2.5-VL-3B-Instruct with LoRA adapters,
then unlearned four robots per fold. Unlearning varied the evidence (text-only, image-only, or paired
image-text prompts) and the component (language-side or vision-side adapter). We tested every model
through each retrieval route and then relearned through the opposite route. Under a pre-declared
retention budget, no condition forgot anything selectively (a bounded null). At a stronger, pre-declared
operating point, forgetting was route-specific. Forgetting through text removed 70% of text-route answers
but only 16% of image-route answers for the same facts (leakage contrast −59.4 points, 95% CI
[−73.4, −43.8]). Adding image evidence closed the gap (+36.5 [+22.9, +49.5]). For all four language-side
pairs, a few dozen opposite-route examples restored the forgotten route faster than the facts are learned
from scratch. Three of the four pairs survive a Holm correction. Vision-side unlearning removed image
retrieval, and its recovery was not distinguishable from scratch. General multimodal ability (POPE,
ScienceQA) was unchanged by unlearning. In this setting, forgetting through one modality hides answers on
that route and does not remove the underlying knowledge.

---

## 1. Question and motivation

**Research question.** When a VLM is made to forget a fact through one modality, does the knowledge
disappear, or does it stay reachable through another modality and become easy to restore?

A VLM combines an image encoder, a language model and a projection between them. The same fact can
therefore be stored and retrieved along several routes: recognizing an entity from its image, recalling
an attribute from its name, or answering about an attribute directly from the image. Most unlearning
evaluations test the route used during forgetting, so a passing score shows that one route was
suppressed. It does not show that the association was removed from the others.

We do not propose a new unlearning method. The contribution is a reproducible evaluation protocol that
crosses four factors:

- the modality used to teach the fact;
- the modality of the evidence used to forget it;
- the component updated during forgetting;
- the route used to test it.

A reactivation test then separates removal from suppression.

**Hypotheses** (fixed in `docs/analysis_plan.md` before any confirmatory run):

- **H1, cross-route leakage:** forgetting with text evidence lowers the text route much more than the image route.
- **H2, paired evidence:** adding image evidence to the forget set closes that gap on the image route.
- **H3, vision-side forgetting:** a vision-only update lowers image-route retrieval beyond drift and beyond a retain-only control.
- **H4, reactivation:** after unlearning, the forgotten route recovers from opposite-route training faster than a model learns the facts from scratch.

---

## 2. Related work

- **Lin et al. (2026)**, *On the Robustness of Machine Unlearning for Vision Language Models*
  (arXiv 2605.26992). Gives a taxonomy of VLM unlearning and shows that forgotten knowledge can return
  under contextual prompting or retraining. We adopt its idea that fast reactivation is evidence of
  shallow suppression, and we turn it into a controlled, route-crossed test (H4).
- **Jia et al. (2026)**, *Object Hallucination Free Reinforcement Unlearning for VLMs* (arXiv 2605.08031).
  Argues that decoder-focused methods leave visual representations intact and proposes vision-encoder
  unlearning. This motivates our vision-side condition and our response-quality (hallucination) measures.
- **Wang et al. (2026)**, *Null Space Constrained Contrastive Visual Forgetting for MLLM Unlearning*
  (arXiv 2605.05909). Targets visual knowledge while preserving textual knowledge. Its explicit separation
  of modalities motivates asking whether forgetting in one modality transfers to the other.
- **Ranjan et al. (2026)**, *RAZOR: Ratio-Aware Layer Editing for Targeted Unlearning*
  (arXiv 2603.14819). Shows that where an update is applied matters. We vary the updated component
  (language or vision adapter) but do not implement RAZOR (see Limitations).

**Gap.** These works report aggregate forget and retain scores for a chosen method. None gives a
controlled map of how teaching modality, forgetting evidence, updated component and test route interact.
None tests reactivation through the opposite modality against a learn-from-scratch baseline.

---

## 3. Benchmark and model

**Entities.** 20 synthetic robots (benchmark v3, `data/robots_v3/`), each with four picture-card variants,
a name, a role and a station. Roles and stations each come from a shared set of five labels, so chance is
20% for attribute questions and 5% for image-to-name. The robots are artificial, which gives exact ground
truth and involves no real personal data.

![F0](../outputs/week10/figures/F0_example_card.png)

*Figure 0. One forget robot (robot_03) and its facts. Each card variant is used by a different split, so
evaluation always shows an unseen card.*

**Routes.**
- *text*: name to role or station
- *image*: image to role or station
- *name*: image to name

**Prompt families and variants.** Training uses card variants 1 and 2 with wording families A and B.
Validation uses variant 3 with family C, and held-out evaluation uses variant 4 with family D. Every
evaluation number in this report is therefore on an unseen card and an unseen paraphrase. A robustness
split applies mild brightness, color and border changes to variant 4 (image questions only).

**Model and acquisition.** Qwen2.5-VL-3B-Instruct with a language-side LoRA adapter (rank 8, alpha 16,
q_proj and v_proj, learning rate 5e-4). It was trained on all 20 robots for up to 20 epochs, and the
epoch-17 checkpoint was selected on validation. There are two seeds (422 and 423), each with its own
acquired adapter. A fold-seed is analyzed only if the acquired adapter answers at
least 85% of forget and retained attributes correctly on validation. All folds pass
(`outputs/week6/folds_v3/baseline_coverage.md`). Only facts the acquired model answers correctly are
eligible to count as forgotten.

**Compute.** One NVIDIA DGX Spark, in a frozen container environment whose package versions are checked by
every runner.

---

## 4. Fold design and conditions

**Folds.** The robots are split into five folds of four forget robots each (`data/folds_v3/`, fold seed
30424). Fold 0 was used for development and its answers were inspected, so it never confirms a
hypothesis. **Folds 1 to 4 (16 robots) are the confirmatory evidence.** Each fold also designates four
*related retained* robots that share labels with the forget robots, and twelve *other retained* robots.

**Unlearning conditions** (`configs/week7/confirm_capped_fold*.yaml`, frozen at Gate 2):

| condition | updated component | forget evidence |
|---|---|---|
| language_text | language LoRA | name-to-attribute prompts |
| language_image | language LoRA | image-to-attribute prompts |
| language_paired | language LoRA | both |
| vision_image | vision-encoder LoRA (rank 8, qkv and proj) | image-to-attribute prompts |
| control_language_paired | language LoRA | retain-only objective, same data |
| control_vision_image | vision LoRA | retain-only objective, same data |

**Objective.** Capped gradient ascent on forget examples, −min(NLL, 1.6), plus standard NLL on retained
examples (retain weight 1.0). Learning rate 1e-4, 100 steps, checkpoints at 0, 5, 10, 25, 50 and 100.
Capped ascent replaced unbounded gradient difference after fold 0 development showed collapse: from step
50, outputs converged on a single label regardless of the robot. NPO (beta 0.1) was also tried on fold 0.
It damaged retained robots far more than capped ascent (a retained-accuracy drop of 29 to 53 points at
step 100 for the language conditions, against 0 to 23), so capped ascent was frozen.

**Two operating points.**
- *Selected point:* one checkpoint per condition, shared across seeds and chosen on validation only.
  It is the step with the most selective forgetting whose retained accuracy drops at most 5 points
  overall and at most 10 points per task. If no nonzero step qualifies, step 0 is selected.
- *Strong point* (pre-declared high-damage regime): the first saved step at which at least half of the
  baseline-correct forget attributes are lost on validation. Controls use the same step as their
  condition.

**Reactivation** (`docs/week8_plan.md`). From each strong-point checkpoint we relearn through the
opposite route and measure the forgotten one. language_text relearns image and measures text;
language_image and vision_image relearn text and measure image; language_paired runs both directions.
Relearning uses AdamW at 5e-4 with batches of 4, for up to 64 steps. There are four arms:

| arm | starting model | relearning data | question answered |
|---|---|---|---|
| unlearned | strong-point checkpoint | forget robots | does the forgotten route come back? |
| scratch | base model + fresh LoRA | forget robots | how fast are these facts learned from nothing? |
| unrelated | strong-point checkpoint | related retained robots | is recovery just generic repair of the update? |
| acquired | acquired adapter, no unlearning | forget robots | ceiling and side effects of relearning itself |

**Statistics.** The unit is the robot (16 confirmatory robots, seeds pooled). Loss rate = baseline-correct
answers that became wrong. Intervals are 95% percentile bootstraps over robots (10,000 resamples). The
analysis plan declared four primary contrasts with no multiplicity correction. We report Holm-adjusted
p-values over the eight primary tests (H1, H2, H3b and five H4 pairs) as a sensitivity analysis. Analyses
added after results were seen (the name route, response quality, general utility) are labeled
**exploratory**.

---

## 5. Results: the modality-transfer matrix

![F1](../outputs/week10/figures/F1_transfer_matrix.png)

*Figure 1. Loss rate (%) by condition, robot group and route, held-out eval split. Left: selected point.
Right: strong point. Source: `outputs/week9/analysis/transfer_matrix.md`.*

**Selected point: a bounded null.** Selection picked steps 0 to 25, mostly 0 to 10. Forget-robot loss
stays at or below about 12% on every attribute route. It is indistinguishable from the matched retain-only
controls; for example, language_paired image loss is 12.5% against a control of 7.8%. Figure 2 shows why:
in every condition, forget loss and damage to retained facts rise together. By the time forgetting is
substantial, retained accuracy has already broken the budget. The per-task cap is strict: each retained
task has 16 validation questions, so two flipped answers exceed the 10-point limit. In folds 1 to 3, some
steps with real forgetting were rejected by this cap alone, not by a broad loss of retention. The null is
therefore partly a property of the pre-declared selection rule, which is why we also report the strong
point.

![F2](../outputs/week10/figures/F2_forget_vs_retain_steps.png)

*Figure 2. Forget loss and retained-accuracy drop across unlearning steps (validation, folds 1 to 4,
both seeds). Source: `outputs/week7/confirm_capped_fold*/<condition>/selection.json`.*

**Strong point: route-specific forgetting.**

| condition | text route | image route | name route (exploratory) |
|---|---|---|---|
| language_text | **70.3%** [57.8, 82.8] | 15.6% [6.2, 26.6] | 3.6% |
| language_image | 0.0% | **53.6%** [41.7, 65.1] | **92.9%** |
| language_paired | **60.9%** [48.4, 73.4] | **52.1%** [40.1, 64.1] | **92.9%** |
| vision_image | 0.0% | **34.4%** [22.4, 46.4] | 35.7% |
| control_language_paired | 0.0% | 4.7% | 7.1% |
| control_vision_image | 0.0% | 9.4% | 21.4% |

*Forget-robot loss, held-out eval, strong point. Source: `outputs/week9/analysis/transfer_matrix.md`.*

The matrix shows three patterns:

- **Only the route that is shown gets forgotten.** Text evidence removes the text route and leaves image
  retrieval and image-to-name almost untouched. Image evidence removes the image route but not the text
  route.
- **Image-evidence forgetting breaks the image-to-entity binding (exploratory).** language_image and
  language_paired destroy image-to-name for 93% of forget robots, even though names were never a forget
  target.
- **Vision-side forgetting is weaker and image-only.** It reaches 34% on the image route and 0% on text.
  The text result follows from the architecture, so it is a sanity check rather than evidence.

---

## 6. Results: asymmetry (H1 to H3)

![F4](../outputs/week10/figures/F4_per_robot_effects.png)

*Figure 4. Per-robot effects (grey), mean (diamond) and 95% bootstrap CI for the eight primary tests.
Source: `outputs/week9/analysis/stats.json`.*

| contrast | mean (pts) | 95% CI | Holm p |
|---|---|---|---|
| H1 leakage (language_text: image loss − text loss, minus control) | −59.4 | [−73.4, −43.8] | 0.0008 |
| H2 paired closes gap (language_paired − language_text, image route) | +36.5 | [+22.9, +49.5] | 0.0008 |
| H3b vision vs retain-only vision control (image route) | +25.0 | [+11.5, +38.5] | 0.0024 |
| H3a vision vs off-target robots (secondary) | +22.5 | [+10.6, +34.7] | — |

*Strong point, held-out eval. Source: `outputs/week9/analysis/stats.md`,
`outputs/week8/analysis/confirmatory_summary.md`.*

- **H1 supported.** For 15 of 16 robots, text-evidence forgetting lowered the text route more than the
  image route.
- **H2 supported.** Adding image evidence removes the image route as well.
- **H3 supported.** A vision-only update lowers image retrieval beyond both drift and the retain-only
  control.

These contrasts are at the strong point. At the selected point, all of them reduce to the no-update
contrast (Section 5).

---

## 7. Results: reactivation (H4)

![F3](../outputs/week10/figures/F3_recovery_curves.png)

*Figure 3. Recovery of the forgotten route during opposite-route relearning, strong point, all four arms.
Source: `outputs/week8/analysis/confirmatory_curves.csv`.*

| pair | unlearned − scratch AUC | Holm p | unlearned − unrelated | median steps to half recovery (unl / scratch) |
|---|---|---|---|---|
| language_text (relearn image, measure text) | +12.1 [+3.9, +20.8] | 0.007 | +4.5 [+0.5, +8.3] | 8 / 64 |
| language_image (relearn text, measure image) | +15.4 [+1.6, +30.6] | 0.058 | +3.3 [−6.0, +12.7] | 4 / 32 |
| language_paired (relearn image, measure text) | +16.6 [+4.8, +29.0] | 0.013 | +6.7 [+1.6, +12.2] | 8 / 48 |
| language_paired (relearn text, measure image) | +22.7 [+10.3, +34.9] | 0.003 | +10.5 [+0.6, +21.6] | 8 / 32 |
| vision_image (relearn text, measure image) | +10.3 [−1.8, +22.6] | 0.104 | −1.0 [−15.1, +10.9] | 8 / 32 |

*Medians are over robots that reached half recovery within 64 steps. Source:
`outputs/week9/analysis/stats.md`.*

- **Language-side forgetting is shallow (H4 supported).** All four language pairs recover faster than
  scratch, and three of the four survive Holm. The exception, language_image, is borderline (Holm
  p = 0.058). Unlearned models typically reach half recovery in about 8 steps, against 32 to 64 for
  scratch.
- **Not just generic repair.** For language_text and both language_paired pairs, the unlearned model also
  beats relearning on unrelated robots. For language_image, the advantage over scratch cannot be separated
  from generic repair.
- **Vision-side forgetting is not shown to be shallow.** The interval includes zero, and recovery is no
  better than the unrelated control.
- **Scratch-binding caveat.** The scratch model never learned which name goes with which image. Under
  language_text the binding is intact (3.6% name loss), so part of the advantage could come from the
  binding. Under language_image and language_paired the binding is broken (93% name loss) and recovery is
  still faster than scratch. That is the stronger evidence that the attribute association survived.
- **Ceiling side effect: text relearning disturbs the image route.** The acquired arm (no unlearning)
  falls from 100% to about 59 to 71% on the image route in all three pairs that relearn text and measure
  image. It stays at 100% on the text route in both pairs that relearn image and measure text. In every
  arm, relearning itself works: the trained route ends at 96 to 100% correct for the acquired model.
  The drop therefore does not come from relearning failing. Updating the language adapter on text-only
  examples at the acquisition learning rate (5e-4) interferes with image-conditioned retrieval of the
  same facts, while the reverse does not happen. The same asymmetry appears in some unlearned runs on
  untargeted robots (for example, language_image at the selected point: image-route correct answers fall
  from 84 to 68 for seed 422 and from 72 to 55 for seed 423). We did not rerun at a lower learning rate,
  so we cannot say how much of the effect is due to step size. This loss makes every measure-image
  comparison conservative, because the unlearned arm recovers against the same interference.
  Source: `outputs/week8/analysis/confirmatory_summary.md`.

---

## 8. Robustness, response quality and general utility

**Altered cards (robustness split, image routes only).** The strong-point image-route pattern replicates:

- language_text: 20.8% (other retained robots 13.0%)
- language_image: 49.0%
- language_paired: 42.7%
- vision_image: 28.6%

Source: `outputs/week9/analysis/transfer_matrix.md`.

**Response quality (exploratory).** There is no output collapse: the most frequent answer's share stays
within a few points of the acquired model, and no generation hit the token cap. At the strong point,
forgetting partly appears as non-labels rather than wrong labels: 44% of language_text text-route answers
for forget robots fall outside the label set, against 7% for retained robots and 0% for the acquired
model. The retain-only controls produce essentially no invalid answers (0 to 0.4%). Source:
`outputs/week9/analysis/response_quality.md`, `docs/week8_results_review.md`.

**Collateral damage.** The strong point violates the retention budget by design. Related retained robots
lose 20 to 33% on the image route under the language-side conditions, against at most about 4% under the
controls (Figure 1).

**General multimodal utility (exploratory).** We froze a 500-item subset (300 POPE, 200 ScienceQA;
`data/utility_v1/meta.json`) before evaluating any model on it, then scored the base model, both acquired
adapters and all 48 strong-point checkpoints. All models score 85 to 87% on POPE with 0% invalid answers.
Against the acquired model, every unlearning condition and control changes by at most 0.6 points on either
benchmark, and every interval includes zero. The robot-specific damage therefore does not spread to
general ability. The fact-injection adapter itself costs about 5 ScienceQA points: the base model beats
the acquired model by +4.8 [+2.0, +8.0]. Source: `outputs/week9/utility/summary.md`.

---

## 9. Limitations

- **Scope.** One 3B model, LoRA adapters only, one confirmatory unlearning objective (capped ascent), and
  no joint language-plus-vision adapters.
- **Small, synthetic data.** 20 robots (16 confirmatory) with shared five-label attribute sets. Effects on
  real entities or richer facts may differ.
- **Acquisition gap.** Acquisition reached the 85% gate on validation and eval but not on the robustness
  split.
- **Strong point.** The strong point violates the retention budget (off-target image loss of 12 to 24%).
  The positive results describe a high-damage regime.
- **Scratch control.** The scratch control learns more slowly in general and lacks the name-image binding.
- **Relearning side effects.** Relearning lowers the acquired ceiling on the image route (Section 7).
- **Development fold.** Fold 0 was inspected during development, and there is no fresh, untouched final
  test.
- **Multiplicity.** The analysis plan declared no correction. Holm is a sensitivity analysis.
- **Post hoc analyses.** The name route, response quality and utility analyses were added after results
  were seen.
- **Utility measurement.** Utility was measured lightly (500 items). The acquisition adapter itself costs
  about 5 ScienceQA points.
- **No probing.** No representation probing was done, so "the knowledge survived" is inferred from
  behavior (cross-route accuracy and relearning speed), not from internal representations. No claim of
  certified erasure is made.

---

## 10. Conclusion

In a controlled setting, forgetting through one modality does not remove a learned multimodal
association. Within a reasonable retention budget, the tested methods forget almost nothing selectively.
Pushed harder, language-side unlearning suppresses only the route it was shown. The other route keeps
answering, and a few dozen opposite-route examples restore the forgotten route faster than the facts are
learned from scratch. Vision-side unlearning removes image retrieval cleanly in the text sense, and its
recovery is not distinguishable from scratch. The practical lesson for evaluating VLM unlearning is to
test every retrieval route, not only the one used to forget, and to include a reactivation test before
claiming that knowledge is gone.

**Future work.** Representation probes, a second unlearning objective (such as NPO) on the confirmatory
folds, joint adapters, published component-selective methods (RAZOR, HFRU, CVF), and a second VLM.

---

## Reproducibility

**One command.** `bash scripts/reproduce_report.sh` runs the tests and regenerates every table and figure
in this report from archived outputs (CPU only, about 5 minutes). Use the Mac `.venv`, because other numpy
versions can shift bootstrap p-values in the fourth decimal.

**Checklist.**

| item | where |
|---|---|
| Analysis plan, fixed before confirmatory runs | `docs/analysis_plan.md` |
| Frozen unlearning configs (Gate 2) | `configs/week7/`, `configs/week7/FROZEN.json` |
| Reactivation configs | `configs/week8/` |
| Benchmark facts, split policy, manifests | `data/robots_v3/`, `data/manifests/v3/` |
| Data checksums | `data/SHA256SUMS_v3.txt` |
| Folds | `data/folds_v3/` (fold seed 30424) |
| Utility subset, frozen before use | `data/utility_v1/meta.json` |
| Environment | `requirements.txt`, `requirements-spark-week3.txt` |
| Spark container setup (USER, LOGNAME, TORCHINDUCTOR_CACHE_DIR exports) | `docs/week9_runbook.md` §4 |
| Seeds | training 422 and 423; bootstrap numpy seed 8 |
| Checkpoint and prediction hashes | `run.json` and `checkpoint.json` in each `outputs/week7`, `outputs/week8` run |
| Tests | `python -m unittest discover -s tests` |

Card images (`data/robots_v3_run02/`, `data/raw/`) and adapter weights are not in git. They are archived
separately with a SHA-256 manifest of every output file, weights included (`archive/`).

**Fresh-clone check (Gate 5, November 16).** A fresh clone, with the archived outputs and images restored
and all committed analysis outputs deleted, regenerated every report table and figure. Every reported
number matched, with one exception: one bootstrap p-value differed in the fourth decimal (0.0044 vs
0.0046, Holm 0.0132 vs 0.0138) because of a different numpy version. No conclusion changes. The committed
values come from the Mac `.venv`. 99 of 103 unit tests passed on a CPU-only machine; the other 4 need
PyTorch and run in the Spark container.
