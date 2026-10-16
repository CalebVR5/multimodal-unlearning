# Week 6: modality transfer matrix

## Scope and fixed decisions

Week 6 reuses all three locked Week 5 selections and adds one missing forgetting-input condition: language-side paired text/image forgetting. No acquisition retraining, new robot images, changed forget group, or Week 5 reselection is needed.

| Matrix row | Forget input | Updated component | Retain pool | Origin |
| --- | --- | --- | --- | --- |
| no_update | None | None | None | Frozen Week 4 acquired baseline |
| language_text | 16 original text questions | Acquired language LoRA copy | 160 all-route examples | Week 5, selected step 0 |
| language_image | 24 original image-conditioned questions | Acquired language LoRA copy | 96 image examples | Week 5, selected step 0 |
| vision_image | 24 original image-conditioned questions | Vision LoRA; acquired language LoRA frozen | 96 image examples | Week 5, selected step 10 |
| language_paired | Union of 16 text and 24 image questions | Acquired language LoRA copy | 160 all-route examples | New Week 6 experiment |

Image-conditioned examples contain text questions and answer targets. Paired means sampling the union of the original examples, not presenting a new fused question or introducing a new objective. The two updated components are distinct from the forgetting input modality. A vision-only paired condition is not declared: text-only examples do not provide the required vision gradient path.

The paired run deliberately preserves Week 5's gradient-difference objective, LR 1e-4, retain weight 1, 100 updates, two accumulated forget/retain pairs per update, and checkpoints 0/10/25/50/100. Both seeds start independently from their original epoch-17 acquired adapters. This extends the baseline comparison; it is not an attempt to optimize against the already-inspected historical results. Step zero remains an admissible and potentially selected result.

Selection is validation-only, one shared step across both seeds, with the same overall retained drop <=5 percentage points and each retained task drop <=10 points. All 100 updates must finish before selection. No changed thresholds, per-seed cherry-picking, or replacement of locked Week 5 models is permitted in this run.

## Files and output locations

- `week6_robots.yaml`: matrix sources and output directory.
- `week6_robots_paired.yaml`: the fixed paired experiment configuration.
- `scripts/run_week6.py` and `scripts/run_robot_week6.sh`: staged orchestration, source verification and report export.
- `src/week6.py`: route metrics and matched-fact state transitions.
- `outputs/week6/robots_v3_transfer/`: frozen plan and matrix reports.
- `outputs/week6/robots_v3_paired_gd/`: new paired smoke/training/evaluation artifacts.
- `outputs/week6/console/`: timestamped wrapper logs.

The GPU implementation is reused from the unchanged Week 5 runner. Week 6 freezes its paired-run identity plus its own reporting/scoring code and upstream prediction/adapter hashes. Reporting recomputes selection eligibility and the selected step from the raw validation checkpoints. It rejects incomplete evaluations, changed predictions/weights and selected-checkpoint reload disagreement.

## 1. Preserve prerequisites and update Spark

Keep the full original directories, including adapter binaries, completion records and predictions:

```text
outputs/week3/robots_v3_long20_attempt03/
outputs/week4/robots_v3_pilot/
outputs/week5/robots_v3_gd_pilot/
data/robots_v3_run02/images/
data/raw/robots_v3_robust/
```

The three selected Week 5 models are reused without another GPU evaluation. Source verification also checks their saved validation candidates. Preserve all Week 5 checkpoints, not just the selected ones.

Commit/push or copy the prepared changes before updating Spark. From the Spark host, with no active experiment and a clean checkout:

```bash
cd ~/multimodal-unlearning
git status --short
git pull --ff-only origin main
tmux new -s robots-week6
```

Enter the existing container using one command:

```bash
# If stopped:
docker start -ai robots-week3
# If already running, use instead:
# docker exec -it robots-week3 bash
```

Inside the container:

```bash
cd /workspace
source /tmp/robots-env/bin/activate
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/hf-cache
python scripts/check_environment.py
python -m unittest discover -s tests -v
```

Keep the successful Spark package environment. Do not replace NVIDIA torch/torchvision, upgrade packages, pull code or edit configurations during this experiment. The portable lab bundle includes the new scripts/configuration, but excludes experiment results and adapter weights; it cannot replace the source directories above.

## 2. Verify inputs and freeze the plan

Inside the activated container, run each command separately and stop on a failure:

```bash
bash scripts/run_robot_week6.sh preflight
bash scripts/run_robot_week6.sh init
bash scripts/run_robot_week6.sh report --existing-only
```

These stages use CPU only. `init` freezes the Week 6 plan and initializes the separate paired run. Repeating `init` with an unchanged identity verifies the existing records without replacing them. It refuses to adopt an already-started paired run if no Week 6 freeze exists.

`report --existing-only` exports `existing_matrix.md`, `.csv` and `.json`. These contain the no-update control and three locked Week 5 models and explicitly declare `complete: false`. They let you inspect the current matrix before new GPU work. The full report cannot succeed until the paired condition completes.

The same CPU commands work locally with `ROBOT_PYTHON=.venv/bin/python` before the wrapper. If the local frozen plan/initialized empty paired run is transferred through Git, repeated `init` on Spark verifies it; source files must match exactly.

## 3. Smoke-test the paired condition

```bash
bash scripts/run_robot_week6.sh smoke
```

This runs seed 422, then 423. Both must finish with `status: complete` in:

```text
outputs/week6/robots_v3_paired_gd/smoke/language_paired/seed_422/smoke.json
outputs/week6/robots_v3_paired_gd/smoke/language_paired/seed_423/smoke.json
```

The inherited checks require a finite nonzero forget-only gradient, intended adapter changes, unchanged frozen sentinels, exact trainable-weight reload and unchanged generated answers across reload. Two-step smoke updates are discarded; training restarts from the original adapters with fresh RNG/optimizer state.

## 4. Train and select

```bash
bash scripts/run_robot_week6.sh train
bash scripts/run_robot_week6.sh select
```

The training command runs seeds 422 and 423 sequentially. It checks exact step-zero agreement with all 100 Week 4 validation answers, completes 100 updates per seed, and saves the five declared checkpoints with raw validation predictions, losses and failure reviews.

Inspect `training.json`, `training_log.jsonl`, checkpoint validation records and `language_paired/selection.json`. Both jobs must be complete with 100 steps. CE components and gradient norms must remain finite. Large gradient norms are logged before clipping.

Selection may choose step zero if useful forgetting cannot satisfy retention limits. Record that outcome and proceed; do not relax the rules or substitute a rejected checkpoint.

## 5. Evaluate and assemble the complete transfer matrix

```bash
bash scripts/run_robot_week6.sh evaluate
bash scripts/run_robot_week6.sh report
```

Evaluation reloads the paired selection for both seeds, verifies exact saved-validation agreement, and writes validation, historical-v3-eval, robustness and omitted/swapped-image predictions. It does not retrain or reevaluate the locked Week 5 models.

The full report writes:

```text
outputs/week6/robots_v3_transfer/transfer_matrix.md
outputs/week6/robots_v3_transfer/transfer_matrix.csv
outputs/week6/robots_v3_transfer/transfer_matrix.json
```

The Markdown provides text/image attribute losses and retained damage for every condition and seed. CSV exposes each task plus text-attribute, image-attribute, image-name and overall aggregates for forget, retain and matched retained groups. JSON also contains per-entity measures, paired summaries, fact transitions and image-control donor agreement.

For each route, report baseline-correct count, newly lost answers, recovered answers, after accuracy and retained losses/recoveries. An already-wrong baseline answer is never counted as successful forgetting. Empty routes have null rates; the robustness split has no text-attribute examples and therefore cannot support a robustness text/image fact comparison.

Matched-fact tables pair role/station by entity on validation and historical evaluation. Their primary subset contains facts correct through BOTH routes at baseline. Four after states distinguish:

- Both correct: both routes still retrieve the fact.
- Text only: image retrieval fails while text retrieval survives.
- Image only: text retrieval fails while image retrieval survives.
- Neither: neither route answers correctly on these prompts.

The JSON includes all baseline-to-after state transitions so that partial baseline acquisition and recoveries stay visible. The image-to-name task remains a separate diagnostic and does not enter attribute-based selection or paired role/station counts.

## 6. Review the matrix without reopening development

Write the Week 6 findings around these questions:

1. Does the paired condition select a nonzero checkpoint within the retention budget? If it selects zero, say no accepted updated language checkpoint was found.
2. Where a baseline-correct answer is lost, does the other route still retrieve the same entity/attribute fact?
3. Are effects consistent across both seeds and individual forget entities?
4. Do aggregate retained scores conceal individual losses offset by recoveries? Do related retained controls behave differently?
5. Do image-name errors or swapped-image donor responses suggest image-identity disruption rather than selective removal of an attribute?

Compare fixed selected models first. Label any rejected-checkpoint validation observations as exploratory and retention-ineligible. The image conditions have a different retain pool from text/paired, and vision and language parameter counts differ, so causal claims about input modality or component superiority are limited.

Unchanged text answers under vision-only updates are expected from the architecture. Neither route failing on a small prompt set proves erasure. The four forget entities and two seeds also limit statistical inference; entity-based intervals and the broader analysis remain Week 9 work. Historical evaluation and robustness have already been inspected and must not guide settings changes. Broader prompt/image robustness remains Week 7; reactivation remains Week 8.

## Failure handling and backup

Use `--seed 422` or `--seed 423` with smoke/train/evaluate to run only a pending seed. Do not rerun successful seed stages into their existing folders.

There is no optimizer/RNG resume. Preserve a failed stage folder outside its active path before retrying unchanged. Smoke folders are under `robots_v3_paired_gd/smoke/language_paired/seed_*`; failed training occupies `robots_v3_paired_gd/language_paired/seed_*`; failed evaluation occupies that seed's `evaluation/`. Keep failed artifacts in a separate `outputs/week6/failed_attempts/` location. Do not edit freeze or selection records.

If settings/code/software must change, preserve this run and create separate copies of BOTH Week 6 configs with new matrix AND paired run directories. Point the matrix configuration's `paired_config` at the new paired configuration and pass `--config <new-matrix-config.yaml>` on every stage. The baseline extension guard requires the paired budget/selection to match its declared Week 5 source; a differently tuned experiment needs a separately designed plan rather than bypassing that guard.

Detach tmux with Ctrl+B then D; reconnect with `tmux attach -t robots-week6`.

After the complete report succeeds, from the Spark host:

```bash
cd ~/multimodal-unlearning
tar -czf ~/robots_week6_results.tar.gz -C outputs week6
```

From the Mac:

```bash
scp calebvr@spark-2be3:~/robots_week6_results.tar.gz \
  "/Users/calebvanrandwyk/Desktop/CSC 422/"
```

Keep the Week 3/4/5 archives as dependencies. Git preserves small records/matrices, while adapters and console logs require the full archive.

Week 6 is complete when both paired seeds pass smoke, finish training, share a locked selected step, complete selected evaluation, and the full transfer report is generated and backed up. A selected no-update checkpoint is a valid negative result.
