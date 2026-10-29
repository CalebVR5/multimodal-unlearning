# Week 8 runbook (DGX Spark): reactivation and strong-point evaluation

Read `docs/week8_plan.md` first; it declares what is fixed before any run. Week 8 does no unlearning
training. It reads the Week 7 checkpoints (all steps, both seeds, folds 0 to 4), which must still be on the
Spark under `outputs/week7/`.

Four phases: **A** pilot on fold 0 (about 3 h), **B** decide and freeze, **C** folds 1 to 4 (about 12 to
14 h), **D** analyze and back up.

## 0. Push from the Mac, pull on the Spark

On the Mac (repo folder):

```bash
git add src/week8.py scripts/run_week8.py scripts/run_robot_week8.sh scripts/freeze_week8.py \
        scripts/analyze_week8.py configs/week8/pilot_fold0.yaml tests/test_week8.py \
        docs/week8_plan.md docs/week8_runbook.md README.md
git commit -m "Week 8: reactivation runner, pilot config, analysis and plan"
git push origin main
```

On the Spark host, with nothing running:

```bash
cd ~/multimodal-unlearning
git status --short          # should be clean apart from ignored outputs
git pull --ff-only origin main
tmux new -s robots-week8
docker start -ai robots-week3        # or: docker exec -it robots-week3 bash   (if already running)
```

Inside the container, in every new shell or tmux window:

```bash
cd /workspace                         # the repo, where you ran Week 7
source /tmp/robots-env/bin/activate
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/hf-cache
export USER=robots LOGNAME=robots
export TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_1006
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
python -m unittest discover -s tests          # all tests, including the 17 Week 8 tests, should pass
```

## A. Pilot on fold 0 (validation only)

```bash
bash scripts/run_robot_week8.sh preflight configs/week8/pilot_fold0.yaml
```

CPU only, writes nothing. It re-verifies the Week 7 run, every checkpoint hash and the relearning sets,
then prints the operating points. Expect: `language_text` step 50 (14/16), `language_image` 100 (9/13),
`language_paired` 100 (16/29), `vision_image` 100 with "threshold not reached", and 18 arms x 2 seeds.
Stop if anything differs.

```bash
bash scripts/run_robot_week8.sh all configs/week8/pilot_fold0.yaml
```

`all` locks `outputs/week8/pilot_fold0/plan.json`, then runs every arm for both seeds in priority order.
Each run loads a model, checks that step 0 reproduces the saved Week 7 answers, trains 16 small steps and
answers the validation split six times (about 4 to 5 minutes per run). Detach with Ctrl+B then D; reattach
with `tmux attach -t robots-week8`. Progress at any time, from another window:

```bash
bash scripts/run_robot_week8.sh status configs/week8/pilot_fold0.yaml
```

To run a subset, pass an arm id or prefix and optionally a seed, e.g.
`bash scripts/run_robot_week8.sh relearn configs/week8/pilot_fold0.yaml scratch 422`.

## B. Decide and freeze

```bash
python scripts/analyze_week8.py --pilot
```

Read `outputs/week8/analysis/pilot_summary.md` and apply the rules in `docs/week8_plan.md`, "What the pilot
may change":

- **Settings fine**: freeze.
- **Too fast** (everything recovers by k = 1) or **too slow** (scratch trained route < 50% at k = 16):
  copy the config to `configs/week8/pilot_fold0_b.yaml`, change only `run_dir` (e.g.
  `outputs/week8/pilot_fold0_b`) and the one setting, rerun phase A with it, then freeze from that file.

Freeze (one-way; writes `configs/week8/confirm_fold{1..4}.yaml` and `configs/week8/FROZEN.json`):

```bash
python scripts/freeze_week8.py --from-pilot configs/week8/pilot_fold0.yaml
```

Commit the frozen files **before** any confirmatory run. Copy `outputs/week8/analysis/pilot_summary.md` to
`docs/week8_pilot_review.md` with a few lines on what you decided, and commit it with them:

```bash
git add configs/week8/ docs/week8_pilot_review.md
git commit -m "Week 8: freeze reactivation settings after fold 0 pilot"
git push origin main
```

(If you edit on the Mac instead, pull on the Spark before phase C. Any change to the Week 8 code or the
frozen configs afterwards makes the confirmatory runs refuse to start.)

## C. Confirmatory folds 1 to 4

One fold at a time, in tmux. Two overnight sessions of two folds each is a comfortable pace.

```bash
for f in 1 2 3 4; do
  bash scripts/run_robot_week8.sh preflight configs/week8/confirm_fold$f.yaml
  bash scripts/run_robot_week8.sh all configs/week8/confirm_fold$f.yaml
done
```

For each fold, `all` locks the plan, evaluates the strong-point checkpoints and matched retain-only
controls on eval and robustness (`heldout`), then runs the reactivation arms, measuring the eval split.
Completed runs are skipped, so rerunning the same command after an interruption picks up where it stopped.

## Failures (preserve and rerun)

A failed run leaves a folder with `"status": "failed"` and the error in `relearn.json` (or
`evaluation.json` for `heldout`), and the stage stops. Never delete or overwrite it:

```bash
mkdir -p outputs/week8/failed
mv outputs/week8/confirm_fold2/arms/<arm_id>/seed_423 outputs/week8/failed/confirm_fold2__<arm_id>__seed_423
bash scripts/run_robot_week8.sh all configs/week8/confirm_fold2.yaml     # reruns only what is missing
```

A CUDA out-of-memory error is recorded as `memory_error: true`; check nothing else is using the GPU, then
rerun. If code or settings have to change, that is exploratory: keep the frozen runs, use a new config and
`run_dir`, and label the results as such. If time runs short, the priority order already guarantees the
strong-point unlearned and scratch arms ran first; list whatever is missing in the results review.

## D. Analyze and back up

```bash
python scripts/analyze_week8.py --confirmatory
```

Writes `outputs/week8/analysis/confirmatory_summary.md`, `.json` and `confirmatory_curves.csv`
(recovery-curve data for the Week 10 figures). The summary ends with a list of missing runs; Gate 4's
precondition is that it says "none" or each entry is explained.

From the Spark host:

```bash
cd ~/multimodal-unlearning
tar -czf ~/robots_week8_results.tar.gz -C outputs week8
```

From the Mac:

```bash
scp calebvr@spark-2be3:~/robots_week8_results.tar.gz "/Users/calebvanrandwyk/Desktop/CSC 422/"
```

Unpack into the repo's `outputs/` and write `docs/week8_results_review.md` from the summary.

## Rules

- Do not edit Week 3 to 7 files, `configs/week7/*` or anything under `outputs/week7/`. Week 8 verifies
  their hashes and refuses to run if they changed.
- Do not edit `configs/week8/confirm_fold*.yaml`, `configs/week8/FROZEN.json` or the Week 8 code after
  freezing.
- Fold 0 results are development only; held-out claims come from folds 1 to 4.
