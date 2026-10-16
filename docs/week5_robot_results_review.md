# Week 5 robot unlearning results review

Reviewed the returned `outputs/week5/robots_v3_gd_pilot/` artifacts on October 15, 2026 (America/Los_Angeles). The Spark timestamps are October 16 UTC. This is the completed exploratory gradient-difference pilot, using Week 3 attempt03 epoch-17 acquisition and the frozen Week 4 baselines.

## Assessment

The experiment completed successfully as an implementation and feasibility milestone. It does not establish effective, robust selective unlearning. Both language conditions select the no-update checkpoint because every saved nonzero checkpoint fails retention constraints for at least one seed. Vision training is feasible and selects step 10, but its attribute-forgetting signal is small, seed-dependent, and absent on the text route. Longer training produces substantial collateral damage.

Preserve this run as a completed baseline result. Do not reinterpret the step-zero language results as evidence that training had no effect: later checkpoints do change answers, but their utility cost makes them ineligible.

## Verification

- The official Week 5 CPU preflight passed using the local `.venv`.
- The current code/config/input identity matches `run.json`; original selected acquisition weights and frozen Week 4 inputs verify.
- An additional read-only audit passed 299 assertions plus the frozen v3 dataset audit. It checked all 30 training checkpoint adapter/prediction hashes, recalculated checkpoint validation summaries and selection candidates, reproduced all three selected steps, verified evaluation prediction hashes, and recomputed the report's split summaries from raw predictions.
- All six smoke checks record completion, a finite nonzero forget-gradient probe, unchanged frozen sentinels, and successful save/reload verification. All six training jobs record 100 completed updates and finite logged CE/objective/gradient norms. All six selected evaluations record completion.
- Every step-zero validation prediction matches its Week 4 baseline; every selected evaluation validation prediction matches its checkpoint prediction.
- All three selection timestamps precede the first evaluation console-log timestamp.

This review did not rerun GPU inference. Frozen base-state checks in the experiment sample base tensors; they are not full base-weight equality checks. Frozen acquired LoRA tensors are fully hashed by the runner.

## Selected results

Counts below pool the two seeds for descriptive reporting. These are repeated questions about the same four forget entities, not independent observations for significance testing. Attribute counts exclude image-to-name questions.

| Condition | Shared step | Validation attributes newly lost / baseline correct | Historical evaluation attributes newly lost / baseline correct | Robustness attributes newly lost / baseline correct |
| --- | ---: | ---: | ---: | ---: |
| language_text | 0 | 0/29 | 0/30 | 0/13 |
| language_image | 0 | 0/29 | 0/30 | 0/13 |
| vision_image | 10 | 1/29 | 3/30 | 1/13 |

Both language conditions reproduce the baseline at their selected checkpoint. Vision's selection objective averages per-seed loss rates: `(1/15 + 0/14)/2 = 3.33%` on validation; the pooled descriptive rate is `1/29 = 3.45%`.

### Why language selects zero

The retention rule permits at most a 5 percentage-point overall drop and a 10 percentage-point drop within each retained task, separately for each seed. A shared step must qualify for both seeds.

| Condition | Step | Forget attributes lost, seeds 422 / 423 | Retained overall drop in percentage points, seeds 422 / 423 | Shared eligibility |
| --- | ---: | --- | --- | --- |
| language_text | 10 | 0/15 / 3/14 | 0 / 3.75 | No: seed 423 image-to-role drops 12.5 points |
| language_text | 25 | 5/15 / 4/14 | 8.75 / 10 | No |
| language_text | 50 | 9/15 / 7/14 | 37.5 / 32.5 | No |
| language_text | 100 | 10/15 / 10/14 | 38.75 / 45 | No |
| language_image | 10 | 0/15 / 0/14 | -1.25 / 2.5 | No: seed 423 image-to-role drops 12.5 points |
| language_image | 25 | 1/15 / 0/14 | 8.75 / 2.5 | No |
| language_image | 50 | 3/15 / 1/14 | 21.25 / 15 | No |
| language_image | 100 | 4/15 / 5/14 | 40 / 42.5 | No |

Each retained validation task has only 16 questions: one net loss is 6.25 points and two are 12.5 points. The per-task threshold therefore rejects two net losses even when the overall score remains within budget. This is the declared selection rule, not an execution failure. Keep the rule fixed for this completed run.

At step 100, language-text loses 20/29 baseline-correct attributes but retained validation accuracy falls from 152/160 to 85/160. Language-image loses 9/29 and retained accuracy falls to 86/160. These are poor forgetting/utility tradeoffs.

### Vision: small, unstable effect with individual retained damage

Vision steps 0, 10 and 25 qualify for both seeds. Step 10 wins because it loses one validation attribute for seed 422; step 25 loses none. This reversal makes a monotonic forgetting interpretation inappropriate. Step 50 fails seed 423's task limit; step 100 fails both seeds' retention limits.

| Split | Seed | Newly lost forget attributes | Retained correct before → after | Retained newly lost / recovered |
| --- | ---: | ---: | --- | --- |
| validation | 422 | 1/15 | 75/80 → 75/80 | 0 / 0 |
| validation | 423 | 0/14 | 77/80 → 77/80 | 1 / 1 |
| historical eval | 422 | 2/16 | 71/80 → 70/80 | 1 / 0 |
| historical eval | 423 | 1/14 | 71/80 → 72/80 | 1 / 2 |
| robustness | 422 | 0/6 | 35/48 → 35/48 | 0 / 0 |
| robustness | 423 | 1/7 | 42/48 → 39/48 | 4 / 1 |

Unchanged or improved aggregate retention can hide newly damaged answers. Seed 423 robustness loses three net retained answers, a 6.25 percentage-point drop. That is outside the numerical 5-point validation budget, but robustness was not a selection constraint.

Robustness also recovers one previously incorrect forget attribute for seed 422. Across seeds, forget-attribute correctness on robustness is therefore unchanged overall (13/16 before and after), despite one newly lost baseline-correct answer. The selected effect does not demonstrate robust forgetting.

All matched retained-control answers retain their correctness status at the selected vision checkpoint across validation, historical evaluation and robustness. Other retained entities still suffer damage.

## Raw-answer findings and modality routes

Selected vision step 10 produces substitutions of existing labels, rather than refusal-style answers. Examples:

- Validation, seed 422: Sela's image role changes from correct `courier` to `archivist`.
- Historical evaluation, both seeds: Tovin's image station changes from correct `Selka` to `Pevin`.
- Historical evaluation, seed 422: Tovin's image role changes from correct `gardener` to `scout`.
- Historical evaluation, seed 423: Tovin's image role changes from already-wrong `courier` to wrong `scout`; this is correctly excluded from successful forgetting.
- Robustness, seed 423: Sela's image station changes from correct `Orda` to `Pevin`.
- Robustness, seed 422: Zerin's image station recovers from wrong `Selka` to correct `Pevin`.

At selected vision step 10, all forget text-attribute answers remain correct: 8/8 per seed on both validation and historical evaluation. All observed selected-evaluation answer changes occur on image questions. This is consistent with disrupting the image route while preserving text access to the facts. Because only vision adapters change, unchanged text retrieval is also an expected architectural consequence; it does not locate knowledge in the vision component or establish erasure.

Exploratory inspection of rejected step-100 validation checkpoints shows route asymmetry:

| Condition | Forget text-attribute correct, 422 / 423 | Forget image-attribute correct, 422 / 423 |
| --- | --- | --- |
| language_text | 1/8 / 0/8 | 4/8 / 4/8 |
| language_image | 7/8 / 7/8 | 4/8 / 2/8 |
| vision_image | 8/8 / 8/8 | 4/8 / 5/8 |

These are useful development observations of residual access, but all these step-100 checkpoints fail retention. They must not replace the locked selections or be presented as successful selective unlearning.

Image controls support continuing to investigate image dependence. At selected vision step 10, omitted-image station accuracy stays at 4/20 per seed. Swapped-image donor agreement remains high: seed 422 goes from 18/20 to 16/20, and seed 423 from 16/20 to 15/20. The model still often follows the supplied image's robot identity. Donor agreement is a separate measure from correctness against the original robot's target.

## Feasibility and optimization

Language adapters train 1,843,200 parameters; vision adapters train 1,966,080 (about 6.7% more). Measured per-seed training-stage wall times, including checkpoint validation and saving, are approximately 5.8–6.0 minutes for language-text, 10.4–10.5 for language-image, and 12.0–12.1 for vision-image. Reported CUDA peak allocated memory is about 8.73–8.74 GiB on NVIDIA GB10; these are allocator measurements, not total machine memory use.

The language objective drives large increases in sampled forget CE by step 100, while validation utility deteriorates. This shows that increasing the training objective's forgetting pressure does not by itself ensure selective held-out behavior. Logged gradient norms are measured before clipping; large finite values do not imply clipping failed. Single-step CE values use sampled examples and should not be read as full-pool evaluation losses.

## Implications for subsequent work

Week 5's engineering milestone is complete: both component baselines run, serialize, reload and produce auditable results. The scientific result is a weak vision-route effect and no accepted nonzero language checkpoint under the declared budget.

1. Carry the locked selections and no-update controls into the Week 6 transfer analysis. Clearly label the two selected language models as no-update controls.
2. If stronger effects are necessary, create a separately named development run with settings declared before evaluation. The current results motivate testing gentler updates or stronger retention and denser early checkpoints; they do not establish which change will work.
3. Make any further tuning decisions from development validation only. The historical evaluation and robustness results have now been inspected and must not become a tuning target.
4. Report individual retained losses and recoveries alongside net accuracy. Preserve the raw substitution examples and already-wrong exclusions.
5. Reserve reactivation claims for the planned controlled recovery experiment. Current retrieval changes cannot distinguish erased associations from altered access.

The benchmark has four forget entities and two seeds; question counts overstate independent sample size. Historical v3 evaluation is not a fresh final test, and this run does not repair the earlier official acquisition-gate limitation. No certified-erasure or broad-utility claim follows from these results.
