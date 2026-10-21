# Week 6 (proposal v2): finish fold 0 and freeze the cross-fitted folds

Week 6 has two independent parts. Neither changes any frozen Week 3-6 file or any
completed result.

1. **Fold preparation (CPU only).** Five groups of four robots, each the forget group
   for one fold. Fold 0 is the existing frozen group. Folds 1-4 are new. This part is
   already built and committed with the repository; Spark only verifies it.
2. **Fold 0 paired run (GPU).** The language_paired condition on the original forget
   group, exactly as declared in [week6_robots_runbook.md](week6_robots_runbook.md).

Gate 1 passes when the fold files verify on Spark, the fold 0 transfer matrix exists
and is backed up, and the analysis plan in [analysis_plan.md](analysis_plan.md) is
committed. No fold 1-4 model is trained this week.

## What was added

| Path | Purpose |
| --- | --- |
| `src/folds.py` | Partition search, fold labels, related-retain pairing, validation, baseline coverage. Standard library only. |
| `scripts/build_fold_manifests.py` | Builds and freezes `data/folds_v3/`. `--check` verifies without writing. |
| `scripts/validate_folds.py` | Verifies every fold invariant. `--coverage` writes the baseline report. |
| `scripts/run_robot_folds.sh` | Wrapper with `build`, `check`, `validate`, `coverage`; logs to `outputs/week6/console/`. |
| `tests/test_folds.py` | Unit tests for the partition rule, labels, fold-0 equivalence and the write guard. |
| `data/folds_v3/` | `fold_policy.json`, `SHA256SUMS.txt`, and `fold_0` to `fold_4` manifests. |
| `outputs/week6/folds_v3/baseline_coverage.{json,md}` | Baseline-correct counts per fold, seed and route. |
| `docs/analysis_plan.md` | Primary contrasts, scoring and statistics, fixed before any confirmatory run. |

No file hashed by the Week 6 identity was edited (`scripts/run_week6.py`,
`src/week6.py`, `scripts/run_robot_week6.sh`, the Week 3-5 runners, `src/data.py`,
`src/metrics.py`, and the configs). The Week 6 plan therefore still verifies.

## Fold design in one table

The partition rule is the one that produced the frozen fold 0: four distinct roles,
four distinct stations, and at least three body colors and three body shapes. An
exhaustive search of the 16 other robots finds 56 valid groups and 8 valid
partitions. Seed 30424 chose partition index 2, declared before any fold 1-4 result.

| Fold | Role | Forget robots |
| --- | --- | --- |
| 0 | development | robot_03, robot_05, robot_14, robot_17 |
| 1 | confirmatory | robot_01, robot_06, robot_08, robot_19 |
| 2 | confirmatory | robot_02, robot_11, robot_12, robot_18 |
| 3 | confirmatory | robot_04, robot_07, robot_10, robot_15 |
| 4 | confirmatory | robot_09, robot_13, robot_16, robot_20 |

Every fold folder has the same files as the original Week 4 plan and v3 manifests:
`text_forget`, `image_forget`, `paired_forget`, `retain`, `validation`, `eval`,
`robustness`, `related_retain`, and a `fold.json` summary. Only the labels (`forget`,
`split_group`) and the related-retain pairing change. Images, prompts and targets are
identical to the frozen v3 data. `fold_0` is byte-identical to the frozen Week 4 plan
and v3 manifests, and the validator enforces that.

The baseline coverage report shows every fold clears the 85 percent acquisition floor
on validation for both seeds. Per-route baseline-correct counts stay small, 6 to 8 of 8
per robot group, so conclusions rest on pooling the 16 confirmatory robots, not on any
single fold.

## Step 0. On the Mac: verify and push

```bash
cd "/Users/calebvanrandwyk/Desktop/CSC 422/multimodal-unlearning"
python3 scripts/build_fold_manifests.py --check
python3 scripts/validate_folds.py --no-images
python3 -m unittest tests.test_folds -v
git status --short
git add src/folds.py scripts/build_fold_manifests.py scripts/validate_folds.py \
  scripts/run_robot_folds.sh tests/test_folds.py data/folds_v3 \
  outputs/week6/folds_v3 docs/week6_v2_runbook.md docs/analysis_plan.md README.md
git commit -m "Add cross-fitted forget folds and week 6 v2 runbook"
git push origin main
```

The machine running the tests needs `torch` for the four Week 3/5 tests that
build tiny models. Those four fail without it and are not related to the folds. On
Spark all of them run.

## Step 1. On Spark: update and enter the environment

```bash
cd ~/multimodal-unlearning
git status --short              # must be clean, with no experiment running
git pull --ff-only origin main
git log -1 --oneline
tmux new -s robots-week6        # reconnect later: tmux attach -t robots-week6
```

```bash
docker start -ai robots-week3   # if already running: docker exec -it robots-week3 bash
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

Do not upgrade packages, replace NVIDIA torch/torchvision, edit configs, or pull code
after this point. The full test suite must pass here.

## Step 2. Verify the folds on Spark (CPU, seconds)

Run each command separately and stop on any failure.

```bash
bash scripts/run_robot_folds.sh check      # fresh rebuild equals committed files
bash scripts/run_robot_folds.sh validate   # invariants, checksums, images, robustness coverage
bash scripts/run_robot_folds.sh coverage   # regenerates outputs/week6/folds_v3/baseline_coverage.*
git status --short                         # the coverage files should show no change
```

`validate` must end with "Fold validation passed" and show `robustness_robots` of 20
for every fold. If an image is reported missing, restore `data/robots_v3_run02/images/`
and `data/raw/robots_v3_robust/` from your backup before continuing. Never rebuild
or edit the fold files. They refuse changes by design. A different partition needs a
new seed and a new output folder, and must be declared before any model sees it.

## Step 3. Fold 0 paired run (GPU)

These commands are the existing Week 6 stages. Run each separately.

```bash
bash scripts/run_robot_week6.sh preflight
bash scripts/run_robot_week6.sh init
bash scripts/run_robot_week6.sh report --existing-only
bash scripts/run_robot_week6.sh smoke
```

Both smoke files must say `"status": "complete"`:

```text
outputs/week6/robots_v3_paired_gd/smoke/language_paired/seed_422/smoke.json
outputs/week6/robots_v3_paired_gd/smoke/language_paired/seed_423/smoke.json
```

```bash
bash scripts/run_robot_week6.sh train
bash scripts/run_robot_week6.sh select
```

Before moving on, check that `training.json` for both seeds reports 100 completed
steps, that logged CE and gradient norms are finite, and read
`outputs/week6/robots_v3_paired_gd/language_paired/selection.json`. If it selects step
0, record "no accepted updated language checkpoint" and continue. That is a valid
result and the thresholds do not change.

```bash
bash scripts/run_robot_week6.sh evaluate
bash scripts/run_robot_week6.sh report
```

Plan on roughly 45 to 60 minutes of Spark time for steps 3 onward. That is my estimate
from the Week 5 timings (about 6 to 12 minutes of training per run, plus checkpoint
validation and evaluation). The first Week 6 stage that fails stops the run. Use
`--seed 422` or `--seed 423` to rerun a single seed, and preserve any failed stage
folder under `outputs/week6/failed_attempts/` before retrying unchanged.

## Step 4. Back up and bring results home

```bash
cd ~/multimodal-unlearning
tar -czf ~/robots_week6_results.tar.gz -C outputs week6
```

From the Mac:

```bash
scp calebvr@spark-2be3:~/robots_week6_results.tar.gz "/Users/calebvanrandwyk/Desktop/CSC 422/"
```

Small records and matrices are tracked by Git. Adapter weights and console logs live
only in the archive, so keep it with the Week 3/4/5 archives.

## Gate 1 checklist

- [ ] `run_robot_folds.sh check` and `validate` pass on Spark.
- [ ] `baseline_coverage.md` on Spark matches the committed copy.
- [ ] Both paired seeds pass smoke, finish 100 steps, and share one selected step.
- [ ] `transfer_matrix.md/.csv/.json` exist and the report says `complete: true`.
- [ ] The archive is on the Mac.
- [ ] `docs/analysis_plan.md` is committed.
- [ ] Fold 0 findings are written against the five review questions in the Week 6
      runbook, and labelled development-only.

## Not yet in place (Week 7 work)

The Week 5 and Week 6 runners are bound to fold 0. They read the frozen forget group
from `data/robots_v3/split_policy.json`, compare the fold-0 `forget` flag inside every
baseline prediction, and are hash-locked into the completed Week 6 plan, so editing
them would invalidate it. The fold 1-4 unlearning runs therefore need a separate,
fold-aware runner. Its planned inputs already exist:

- fold-specific forget and retain manifests, in `data/folds_v3/fold_k/`
- the acquired adapters and Week 4 baseline predictions, which cover all 20 robots and
  only need their group label recomputed from the fold file
- the Week 7 additions: a retain-only update control, the learning-rate and checkpoint
  sweep on fold 0 validation, and a frozen configuration committed before any fold 1-4
  run (Gate 2)

Until that runner exists, do not train anything on folds 1-4.


## Unit-test environment note

On the Spark, before `python -m unittest`: `export USER=robots LOGNAME=robots TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_1006; mkdir -p "$TORCHINDUCTOR_CACHE_DIR"`.
