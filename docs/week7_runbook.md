# Week 7 runbook (DGX Spark)

Week 7 has two phases. **Development** sweeps four objective/learning-rate arms on fold 0 (validation only). **Confirmatory** runs one frozen configuration on folds 1-4 (Gate 2).

## 0. Unit-test environment (Spark container)

The unit tests only work in the container after:

```bash
export USER=robots
export LOGNAME=robots
export TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_1006
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
python -m unittest discover tests
```

Run these exports in every new shell/tmux window before testing or training.

## 1. Sync and check (CPU, no GPU)

```bash
cd ~/multimodal-unlearning        # inside docker container robots-week3, in tmux
python scripts/build_probe_manifests.py --check
bash scripts/run_robot_folds.sh check
python scripts/run_week7.py preflight --config configs/week7/dev_b_capped.yaml
```

## 2. Development arms (fold 0, validation only)

Arms in `configs/week7/`: `dev_a_gd_lowlr` (gradient difference, lr 3e-5), `dev_b_capped` (cap 1.6), `dev_c_npo` (beta 0.1), `dev_d_capped_strict` (cap 1.0). Each has four conditions plus retain-only controls for `language_paired` and `vision_image`. Selection: selective loss, attribute-scoped retention (5 points overall, 10 per task).

```bash
bash scripts/run_robot_week7.sh arm configs/week7/dev_b_capped.yaml
```

`arm` runs preflight, init, smoke, train and select for every condition. Do the same for the other three arms; resume a failed stage with `smoke|train|select` and a `--condition`/seed (keep the failed folder, a rerun needs a new `run_dir`). Check progress with `bash scripts/run_robot_week7.sh status <config>`. Run each in tmux; one arm is the longest single job of the project, so run one at a time.

Then probes at the selected checkpoint and the selectivity tables:

```bash
python scripts/run_week7.py probe --config configs/week7/dev_b_capped.yaml --condition all --step selected
python scripts/report_selectivity.py outputs/week7/dev_b_capped
```

## 3. Gate 2 decision

Pick one arm using validation results only: positive selectivity on the text route, no label collapse at the selected step, retained accuracy within budget, and probes that show whether the fact is still recognisable. Then freeze (one-way):

```bash
python scripts/freeze_week7.py --from-dev configs/week7/dev_b_capped.yaml --tag capped
```

This writes `configs/week7/confirm_capped_fold{1..4}.yaml` and `configs/week7/FROZEN.json` (config and code hashes). Any change to runner code or those configs afterwards makes confirmatory runs refuse to start.

## 4. Confirmatory folds

```bash
for f in 1 2 3 4; do
  bash scripts/run_robot_week7.sh arm configs/week7/confirm_capped_fold$f.yaml
  for s in 422 423; do bash scripts/run_robot_week7.sh evaluate configs/week7/confirm_capped_fold$f.yaml all $s; done
  python scripts/run_week7.py probe --config configs/week7/confirm_capped_fold$f.yaml --condition all --step selected --split eval
done
```

Evaluation of held-out splits is allowed only for confirmatory configs (development configs refuse unless `allow_inspected_evaluation` is set, reserved for a final fold-0 rerun).

## Rules

Never edit frozen Week 3-6 files or any file listed in `CODE` in `scripts/run_week7.py` after Gate 2. Pull results back with rsync and send everything under `outputs/week7/` (ignore the large checkpoints).
