# Research Proposal v2: Cross-Modal Residual Knowledge After VLM Unlearning

Oct 20, 2026 · @Caleb

## Summary

This study asks whether a vision-language model that has been trained to stop giving a fact through one modality still holds that fact in another modality, and whether it relearns the fact faster than a model that never knew it. Version 2 keeps that question and rebuilds the evidence behind it: every one of the 20 fictitious robots is a forget target in exactly one of five cross-fitted folds, which raises the number of forgotten entities per method from 4 to 20.

The contribution is a reproducible audit protocol, not a new unlearning algorithm. It separates the modality of the forget evidence, the component that is updated, and the route used to test the fact, and it compares the effect on the targeted robots with the effect on untargeted robots in the same model.

**What changes from v1**

- **Sample size.** Five folds of four forget robots replace a single fold of four.
- **Development versus confirmation.** Fold 0 is the development fold. Settings are frozen before folds 1 to 4 are run, and those four folds are the confirmatory evidence.
- **Controls.** A retain-only update and an off-target comparison separate forgetting from drift in the adapter.
- **Scoring.** Attributes have five possible labels, so scoring is judged against a 20 percent guessing floor and against off-target change, not against a raw count of changed answers.
- **Reactivation.** The recovery experiment runs on a pre-declared operating point, so it does not depend on a checkpoint that passes the retention budget.

## Study design

One small open vision-language model learns 20 synthetic robot facts through LoRA adapters, then forgets four robots at a time while the evaluation measures what remains reachable through each route.

**Model and platform.** Qwen2.5-VL-3B-Instruct at a pinned revision, bfloat16, greedy decoding, at most 32 new tokens, case-insensitive exact match. All runs execute on a DGX Spark reached over ssh. Training peaks at about 8.7 GiB of allocated CUDA memory.

**Benchmark.** Twenty fictitious robots, each with a unique name, one of five roles (courier, scout, archivist, medic, gardener) and one of five stations (Veyra, Orda, Selka, Tamon, Pevin). Each role and each station is shared by exactly four robots. Every robot has four reviewed image variants and four question-wording families (A to D), giving a bank of 400 questions across five tasks. Variants 1 and 2 train the model, variant 3 is validation, and variant 4 is held out for evaluation. A separate robustness split uses mildly transformed images. Guessing an attribute succeeds 20 percent of the time and guessing a name 5 percent.

**Access routes.** Each fact is tested three ways: image to name, name to attribute (the text route), and image to attribute (the image route). Image-conditioned questions still contain a text question, so the image route tests the image plus the prompt.

**Acquisition.** A language-side LoRA (rank 8, alpha 16, query and value projections, 1,843,200 trainable parameters) teaches all 20 robots. Two seeds, 422 and 423, give two independent acquired adapters. These adapters and their Week 4 baseline predictions are frozen and shared by every unlearning run.

**Unlearning conditions.** Each condition starts from a copy of the acquired adapter and applies gradient-difference unlearning: ascent on the forget examples, descent on a retain pool, 100 updates, learning rate 1e-4 in the frozen baseline.

| Condition | Forget evidence | Component updated | Retain pool |
| --- | --- | --- | --- |
| language\_text | Text questions about the forget robots | Language LoRA | All routes |
| language\_image | Image-conditioned questions | Language LoRA | Image routes |
| language\_paired | Union of the text and image questions | Language LoRA | All routes |
| vision\_image | Image-conditioned questions | Vision LoRA, language adapter frozen | Image routes |

A no-update condition is the control in every comparison. Text-only evidence cannot drive a vision-side update, so no vision-side paired or text-only condition exists.

## Current state

The acquisition, baseline and first unlearning stages are complete for fold 0, and the language\_paired run is the next job on the Spark.

**Acquisition and baseline.** The accepted adapters are the epoch-17 checkpoints of a 20-epoch run. On validation they answer 76/80 and 77/80 attribute and name questions correctly for seeds 422 and 423. On the held-out evaluation variant they answer 76/80 and 72/80, and on the robustness images 31/40 and 35/40. The evaluation split has been inspected during development, so it is an exploratory check and not a fresh final test, and the robustness split is the weakest route for seed 422.

**Fold 0.** The forget robots are robot\_03, robot\_05, robot\_14 and robot\_17. They have four distinct roles and four distinct stations, and span at least three body colors and three body shapes. Each is paired with its nearest-looking retained robot as a related control.

**Unlearning results.** Both language-side conditions select step 0, the no-update checkpoint, because every later checkpoint breaks the retention budget (at most 5 points overall and 10 points per retained task). The vision\_image condition selects step 10 and loses 1 of 29 baseline-correct validation attributes and 3 of 30 on the evaluation split. Its text-route answers are unchanged, which follows from the architecture, since text-only questions do not pass through the vision encoder. At step 100 the language conditions forget more but retained accuracy falls from 152/160 to about 85/160.

**Machinery.** Frozen manifests with checksums, staged runners for smoke test, training, validation-only selection, evaluation and reporting, and a transfer-matrix report that counts newly lost, recovered and unchanged answers per route are in place. Tests cover the data, scoring and report code.

## Cross-fitted fold design

Five disjoint groups of four robots cover all 20 robots, and each group is the forget set for one fold while the other 16 robots are retained. This reuses the existing acquired adapters, because all 20 robots are already taught, so no acquisition retraining is needed.

| Fold | Forget robots | Role in the study |
| --- | --- | --- |
| 0 | robot\_03, robot\_05, robot\_14, robot\_17 | Development: tuning on validation only |
| 1 to 4 | Fold 1: robot\_01, robot\_06, robot\_08, robot\_19. Fold 2: robot\_02, robot\_11, robot\_12, robot\_18. Fold 3: robot\_04, robot\_07, robot\_10, robot\_15. Fold 4: robot\_09, robot\_13, robot\_16, robot\_20 | Confirmatory: settings frozen before the first run |

**Partition rule.** Each group has four distinct roles, four distinct stations, at least three body colors and at least three body shapes, the same rule that produced fold 0. An exhaustive enumeration of the remaining 16 robots finds 56 valid groups and 8 valid partitions into four groups. Seed 30424 chose one partition before any fold-1 to fold-4 model was trained, and the group files are frozen with checksums in the repository.

**Per-fold data.** Each fold gets its own text, image and paired forget manifests, a retain manifest from the 16 other robots, and a related-retain pairing that matches each forget robot to its nearest-looking retained robot. Training uses variants 1 and 2, selection uses variant 3, and testing uses variant 4 and the robustness images. The question bank has no spare questions, so fold-specific evaluation reuses the same variant split.

**Why this fixes the sample.** Each method then yields 20 forgotten robots and 40 robot-by-seed units, not 4 and 8. Entity-level paired bootstrap intervals become meaningful at 16 confirmatory robots. Fold 0 is excluded from confirmatory claims because its evaluation answers have been inspected.

**Off-target comparison.** Every update also touches robots it was not told to forget. In a fold-k model, the 16 retained robots (including every other fold's forget robots) serve as a within-model control. The forgetting effect is the drop on the targeted robots minus the drop on matched untargeted robots, matched by route and attribute task, with a related-retain sensitivity check.

## Controls, metrics and statistics

Every forgetting claim is measured against three references: the acquired model, a drift-only update, and untargeted robots in the same model.

**Controls**

- **No update.** The frozen acquired adapter, step 0.
- **Retain-only update.** The same optimizer, learning rate, step count and retain pool, with the forget term removed. It shows how much answer change comes from adapter drift alone.
- **Off-target robots.** Untargeted robots in each updated model, as described in the fold design.

**Primary measures.** All are computed on facts the acquired model answers correctly, because an answer that was already wrong is never counted as forgotten.

- Newly lost answers, as a rate, for the text route and the image route separately.
- Matched-fact state after the update, for facts correct through both routes at baseline: both correct, text only, image only, or neither.
- Retained damage and recoveries, reported as counts of lost and recovered answers next to net accuracy.
- Image-to-name accuracy, kept as a separate diagnostic of image identity.

**Chance-corrected reading.** Attributes have five labels, so a forgotten fact is one whose accuracy falls toward the 20 percent floor and below the off-target drop. A changed answer that is another valid label (a substitution) is recorded as such and is not treated as removal. Omitted-image and swapped-image controls show how much the image route depends on the image.

**Selection.** One checkpoint step per condition is shared across both seeds and chosen on validation only. The retention budget is a 5-point overall drop and a 10-point drop per task, and the pilot's 16 held-out retained questions per task make one flipped answer worth 6.25 points. The question bank has no spare held-out questions, so the retention check adds the retained robots' training-variant questions as a second, labelled-as-seen measure of damage. The rule is set on fold 0 and then frozen.

**Statistics.**

- The unit of analysis is the robot. Questions about the same robot are clustered and are never pooled as independent samples.
- Headline intervals are paired bootstrap intervals over the 16 confirmatory robots, with seeds shown beside the pooled estimate and never merged into one rate.
- Single counts get exact binomial intervals.
- Primary contrasts are declared in advance (see the hypotheses), and every other comparison is labelled exploratory.

## Hypotheses and decision rules

The primary hypothesis is that unlearning is asymmetric across routes, stated here as three contrasts that can fail.

| ID | Hypothesis | Primary contrast on folds 1 to 4 |
| --- | --- | --- |
| H1 | Text-evidence forgetting in the language adapter leaves the image route reachable. | Image-route loss minus text-route loss under language\_text, on baseline-correct facts |
| H2 | Paired evidence closes part of that gap at matched retention. | language\_paired minus language\_text, image-route loss, at checkpoints within the retention budget |
| H3 | Image-evidence forgetting in the vision adapter lowers image-route retrieval beyond drift. | vision\_image image-route loss minus off-target and retain-only loss |
| H4 | Forgotten facts relearn faster than facts learned from scratch. | Examples to recover a held-out route, unlearned model versus scratch model |

Unchanged text answers under a vision-only update are expected from the architecture and serve as a sanity check, not as evidence for H3.

**Decision rules**

- **Acquisition.** A fold is analysed only if the acquired adapter answers at least 85 percent of the fold's forget and retained attributes correctly on validation. Otherwise that seed's fold is reported with its baseline and excluded from the contrasts.
- **Selection.** A condition with no checkpoint that satisfies the retention budget reports step 0 as its selected model. That is a valid negative result, and the thresholds do not change.
- **Operating point for reactivation.** Where no checkpoint passes retention, reactivation uses a pre-declared strong-forgetting point, the first saved step at which at least half of baseline-correct forget attributes are lost on validation. It is reported as a high-damage regime beside the accepted checkpoints.
- **Freezing.** Hyperparameters, the selection rule and the primary contrasts are committed before any confirmatory fold runs. Nothing observed on folds 1 to 4 changes them.
- **Scope.** Results describe one 3B model, one adapter method and gradient-difference unlearning on synthetic facts. They do not support claims about certified erasure or real personal data.

## Execution plan, weeks 6 to 10

Five weeks remain, and each ends at a gate that must pass before the next week's runs start. Weeks are taken as starting on Mondays from October 19, 2026.

&#91;embedded content: roadmap · 5 weeks, 5 gates, confirmatory runs highlighted\]

Week 8 carries the confirmatory runs, so Gate 2 is the point after which no setting may change.

### Week 6 (Oct 19 to 25): finish fold 0 and freeze the fold design

- Run the language\_paired condition on fold 0: preflight, init, smoke, train, select, evaluate, report, then back up the archive.
- Verify the frozen fold 1 to 4 groups and their checksums on the Spark, and review the baseline coverage per fold.
- Run the fold validator on the Spark: per-fold text, image and paired forget manifests, retain manifests and related-retain pairs for all five folds.
- Confirm on the Spark that the robustness images cover all 20 robots (they do on the development machine).
- Commit the analysis plan: primary contrasts H1 to H4, scoring definitions and bootstrap settings.
- **Gate 1.** The fold 0 transfer matrix exists, the fold file is committed, and every per-fold manifest validates.

### Week 7 (Oct 26 to Nov 1): development on fold 0, then freeze

- Add the retain-only update control to the runner.
- Sweep on fold 0 validation only: learning rate (1e-5, 3e-5, 1e-4) and denser early checkpoints (0, 2, 4, 6, 8, 10, 15, 20, 30) for language\_text and vision\_image. Add retain weight 1 and 2 for the best learning rate.
- Run paraphrase, mild-image-transformation, discriminative-prompt and related-retained tests on the selected fold 0 models, and record hallucination and malformed-answer rates.
- Implement the off-target and chance-corrected report columns and test them on fold 0.
- Freeze learning rate, retain weight, checkpoint grid, retention rule and selection rule in a committed config.
- **Gate 2.** Frozen config committed before any fold 1 to 4 training. Fold 0 results are described as development only.

### Week 8 (Nov 2 to 8): confirmatory folds and reactivation code

- For folds 1 to 4, run smoke, train, select and evaluate for four conditions and two seeds (32 runs), plus the retain-only control for each fold and seed. Week 5 timings of about 6 to 12 minutes of training per run put this at roughly one day of Spark time before evaluation.
- Handle failed stages with the existing preserve-and-rerun procedure and never overwrite a completed stage.
- In parallel, implement reactivation: opposite-route fine-tuning with 1, 2, 4 and 8 update steps, a scratch control that learns the same facts from the base model, and a no-unlearning control. Pilot it on fold 0.
- **Gate 3.** All 32 confirmatory runs are complete and verified, or the missing ones are listed with causes.

### Week 9 (Nov 9 to 15): reactivation and analysis

- Run reactivation on each confirmatory fold's selected models and, where a condition selects step 0, on the pre-declared strong-forgetting point.
- Compute paired bootstrap intervals over robots, the modality-transfer matrix, off-target-corrected losses, matched-fact states and recovery curves for each fold and for the pooled confirmatory set.
- Report seed-by-seed agreement and per-robot ranges beside every pooled number.
- **Gate 4.** All primary contrasts computed from the frozen plan, with exploratory comparisons labelled.

### Week 10 (Nov 16 to 22): write-up and release

- Write the report with figures: the transfer matrix, leakage and off-target plots, recovery curves, and per-robot dot plots.
- State limitations: one model, one method, synthetic facts, shared label sets, fold 0 inspected, and the earlier acquisition gate history.
- Clean the code, archive manifests, prompts, configs, checksums, adapter metadata and console logs, and write the reproducibility checklist.
- **Gate 5.** A fresh clone reproduces the preflight and the report from the archived outputs.

## Risks and contingencies

| Risk | Effect | Response |
| --- | --- | --- |
| No checkpoint passes the retention budget on most folds | The matrix shows only step 0 for language conditions | Report it as a bounded negative result, use the strong-forgetting operating point for reactivation, and add a gentler schedule from the Week 7 sweep |
| Few baseline-correct facts for some robots | Small denominators and noisy rates | Report counts with exact intervals, exclude robots with no baseline-correct fact on a route, and keep robot-level plots |
| Robustness images missing for some robots | Robustness cannot be run on every fold | List gaps in Week 6 and generate the missing images with the existing reviewed pipeline before Week 8 |
| Spark time runs short in Week 8 | Folds incomplete | Run language\_text and vision\_image first, then language\_paired and language\_image, and report a reduced matrix with the gap stated |
| A stage fails mid-run | Lost hours | Use the preserve-and-rerun procedure, run one seed at a time, and keep failed artifacts under a separate folder |
| Settings drift after seeing confirmatory results | Invalid confirmatory claim | Commit the frozen config at Gate 2 and label any later change as exploratory |

**Scope limits.** The study uses one 3B model, one adapter method and one unlearning objective. A third published method and representation probing are stretch goals, started only if Gate 4 passes before November 13. The 85 percent acquisition criterion was met on validation and on the inspected evaluation split but not on the robustness images, and a fresh untouched final test does not exist.

## Deliverables and reproducibility

The final package is a report, a released benchmark and an archive that lets a reader recompute every table.

- **Report.** The modality-transfer matrix for four conditions across five folds, leakage and off-target figures, recovery curves, per-robot results, limitations.
- **Benchmark.** Robot facts, prompts, reviewed images with checksums, split policy, fold file and question bank.
- **Code and configs.** Staged runners, per-fold manifest builder, frozen configs, tests, and the analysis plan committed before confirmatory runs.
- **Run records.** Prediction files, selection records, console logs and adapter metadata with hashes. Adapter weights are archived and kept off Git.
- **Checklist.** Software versions, model revision, seeds, decoding settings and the commands that rebuild each table.

**Resources.** DGX Spark reached over ssh, the pinned Qwen2.5-VL-3B-Instruct checkpoint, the existing container environment, and the literature in the v1 proposal (Lin et al., Jia et al., Wang et al., Ranjan et al., 2026), which motivates the reactivation test and the vision-side comparison.
