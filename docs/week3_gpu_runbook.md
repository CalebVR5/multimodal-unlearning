# Week 3 lab GPU runbook

The code is prepared; no Week 3 model inference or training has been run locally.
Use seeds **422 and 423**. Run from the repository root, on one visible CUDA GPU.

## Transfer and environment

Copy the repository **and `data/raw/`** to the lab computer. Images are ignored by
Git, so a clone alone is insufficient. Keep the image directory structure intact.
Do not transfer the Mac `.venv`; create a Linux environment on the lab machine.
Use its NVIDIA-compatible PyTorch installation, as in the main README. Install
`requirements.txt` around that installation. Qwen also needs a working
`torchvision` installation compatible with that PyTorch build; use the lab's
matching package rather than replacing the NVIDIA stack with a generic wheel.
The baseline needs access to Hugging Face to resolve/download the model.

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export CUDA_VISIBLE_DEVICES=0
python scripts/check_environment.py
python -m unittest discover -s tests -v
python scripts/run_week3.py preflight
```

Confirm that CUDA is available before the model stages. The runner requires the
whole model on one GPU and rejects CPU/disk offload. Week 1's smoke test peaked
at about 8.95 GiB allocated for its small image; this is **not a memory estimate
for the full benchmark**. The actual run records allocated/reserved peaks.

## Data and initial configuration

The Week 3 default is **v2** under `data/manifests/v2/`. It fixes a v1 issue:
120/150 test questions previously repeated validation wording. v2 rewrites all
150 test prompts, preserves variant 4, target facts and forget/retain groups,
and updates the 30 matching related-retain prompts. Train, validation and
robustness files have exactly the original bytes. Original v1 is preserved.

`data/SHA256SUMS_v2.txt` verifies both the original frozen assets and the v2
manifests/generator. Preflight checks every frozen checksum, images, entity/task
coverage, fact consistency, split variants, image byte disjointness, and prompt
separation. To reproduce v2 from the original assets:

```bash
python scripts/build_week3_manifests.py
shasum -a 256 -c data/SHA256SUMS_v2.txt
```

`week3.yaml` sets 5 development epochs, accumulation 4, clipping 1.0, no weight
decay, and gradient checkpointing. `config.yaml` supplies the Week 1 language
`q_proj`/`v_proj` LoRA setup: rank 8, alpha 16, dropout 0, learning rate 0.0005,
microbatch 1, BF16 and the original pixel limits. One epoch is 240 examples and
60 optimizer updates, so each seed initially receives 300 updates. This is a
starting development configuration, not a claim that five epochs will pass.

Answers use greedy decoding with at most 32 new tokens. Scoring uses the existing
case-insensitive exact match after punctuation/article/whitespace normalization;
verbose answers do not receive substring credit. Empty, verbose/multiline and
token-limit responses are separately flagged for review. These heuristics do not
replace primary scoring.

## Run stages in order

All commands below use `outputs/week3/default`. Pass the **same** `--run-dir` to
every command if choosing another name. Do not run model stages with `sudo`.

```bash
set -o pipefail
mkdir -p outputs/week3/default/console
python scripts/run_week3.py baseline 2>&1 | tee outputs/week3/default/console/baseline.log
python scripts/run_week3.py train --seed 422 2>&1 | tee outputs/week3/default/console/train_422.log
python scripts/run_week3.py train --seed 423 2>&1 | tee outputs/week3/default/console/train_423.log
```

The baseline evaluates both validation and test **before any training**. Keep
`baseline/eval*` closed during development. Baseline test scores are only for
post-selection comparison; they must not drive training decisions. Each run
pins the resolved Hugging Face commit SHA for both model and processor, records
package versions, and fingerprints config, runner code and data. Train/test
reject a changed environment, code, config or data within that run.

Each seed starts from the same frozen base revision with a fresh adapter and
optimizer. The runner uses assistant-only loss masking, checks finite loss and
gradients before every optimizer step, clips gradients, verifies sampled frozen
base weights, and saves the adapter plus validation predictions every epoch.
Training failures, including CUDA OOM, are recorded in `seed_*/training.json`;
inspect these and the loss/gradient/memory log before proceeding.

Inspect **validation only**:

- `seed_*/training.json` and `training_log.jsonl`: targets, software, GPU,
  loss, gradient norm, memory, completion/error status.
- `seed_*/epoch_*/epoch.json` and `validation.summary.json`: scores by route,
  task/attribute, entity and forget/retain group, with numerator/denominator.
- `seed_*/epoch_*/validation_failure_review.json`: wrong answers, malformed
  response flags, base-already-correct answers and regressions.

If development indicates another LR, epoch budget, model/pixel setting or LoRA
configuration is needed, preserve the current run and start a **new run directory**
with updated settings. Repeat its baseline before training. Do not use test scores
to decide the revised configuration. There is no automatic training resume;
move a failed seed folder aside before retrying that same seed unchanged, or use
a fresh run directory for changed settings. Archive the failure logs.

When validation development is finished:

```bash
python scripts/run_week3.py select
python scripts/run_week3.py test --seed 422 2>&1 | tee outputs/week3/default/console/test_422.log
python scripts/run_week3.py test --seed 423 2>&1 | tee outputs/week3/default/console/test_423.log
python scripts/run_week3.py report
```

`select` locks **one shared epoch** maximizing mean validation role/location
accuracy across both seeds; ties choose the earliest epoch. It reads no test
predictions and records selected adapter hashes. Both seeds must have completed.
The test stage reloads each selected adapter and refuses to overwrite test output.
If a test stage fails, preserve its failed folder by moving it aside and retry
only that seed with the unchanged selection; never revise training from partial
test results. The report requires complete primary and diagnostic predictions.

After primary test evaluation, each adapter answers the 30 image-to-location
questions with no image and with a cyclically swapped image from another entity.
These diagnostics measure accuracy against both original and donor locations,
and are excluded from aggregate scores. A drop without the correct image and
success on donor locations supports use of learned image associations; visual
similarity and pre-existing food knowledge still limit interpretation.

## Week 4 decision and saved outputs

Read `report.md` for zero-shot and trained accuracy by task and seed, then inspect
`report.json` and `test/seed_*/failure_review.json` for route/attribute/entity/group
scores, zero-shot gains, base-incorrect subset scores, regressions and location
controls. Raw predictions are retained in JSONL files alongside every summary.

The proposal's **85% association gate** is defined here as role/location accuracy
across both attribute routes: 120 test questions per seed, requiring at least
102/120 correct **for each seed**. Image-to-name is excluded from this association
score so descriptive names cannot inflate it. The report also provides a stricter
readiness check requiring all five tasks to reach 85% for each seed (26/30 per
task); it reports this separately from the proposal gate. Review forget/retain
scores and failure cases before deciding on unlearning. If performance falls
short, simplify/version the benchmark or revise training using development data
before proceeding. Do not label improvements as newly learned facts when the
zero-shot baseline was already correct.

Back up `outputs/week3/default/` before leaving the lab: `run.json`, baseline
predictions, per-seed training logs and adapters, `selection.json`, final raw
predictions/diagnostics/reviews and the reports. These outputs are Git-ignored.
Record the actual lab software and GPU results; local CPU tests do not establish
CUDA compatibility, memory feasibility, or achieved accuracy.
