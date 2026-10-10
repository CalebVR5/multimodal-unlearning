# Second robot acquisition attempt: 20 epochs, validation only

The completed Spark run is `outputs/week3/robots_v3_spark_run02`. Its association
scores are 62/80 and 72/80 for seeds 422/423. Preserve its files and selected
adapters. The run review is `docs/week3_robot_results_review.md`; the reproducible
integrity record and matching historical source are in that run's `review/`.

## What changes

`week3_robots_long.yaml` changes only the budget (10 to 20 epochs), probe epochs
(1, 5, 10, 15, 20), output directory, and evaluation policy. The 20 robots,
groups, train/validation manifests, base revision, LoRA targets/rank, precision,
learning rate, image limits and exact-match scoring stay the same. Each seed
starts with a fresh adapter: 50 updates per epoch, 1,000 updates total. There is
no optimizer/RNG resume; do not load the old adapter as a supposed exact resume.

This is a development attempt. Baseline runs on validation only; training
validates every epoch. Selection uses the same shared-epoch mean association
criterion and earliest-epoch tie break. `test` is explicitly blocked, including
after selection. `report` writes `development_report.json` and `.md`, never a
final-test gate result. The existing v3 test remains a historical result.

## Update the Spark checkout

After the preparation changes have been committed/pushed or otherwise copied,
update `~/multimodal-unlearning` on the Spark before initializing the new run.
Do not pull during an active experiment. There are no new images to transfer
if the original two robot image directories are still present there.

If Git transfer is unavailable, the rebuilt `outputs/lab_bundles/robots_v3_lab.zip`
contains the current code/configuration and frozen data, including the new
wrapper, pinned application requirements and this runbook. Extract it into a
separate clean folder, rather than overwriting the completed run.

From a Mac terminal, transfer the bundle if needed:

```bash
scp "/Users/calebvanrandwyk/Desktop/CSC 422/multimodal-unlearning/outputs/lab_bundles/robots_v3_lab.zip" \
  calebvr@spark-2be3:~/robots_v3_lab.zip
```

Use the SSH address/options that already work. The ZIP excludes results and
weights; keep the full returned run backed up independently.

## Container and environment

Prefer the already working `robots-week3` NVIDIA 25.11 container. From the
Spark host, enter tmux and attach to a stopped container:

```bash
tmux new -s robots-week3-long
docker start -ai robots-week3
```

If the container is already running, use `docker exec -it robots-week3 bash`
instead. Docker commands may need `sudo` depending on lab permissions.
Inside the container:

```bash
cd /workspace
source /tmp/robots-env/bin/activate
```

For a new container, use the same image `nvcr.io/nvidia/pytorch:25.11-py3`, mount
the Spark checkout at `/workspace` and persistent Hugging Face cache at
`/hf-cache`, set `HF_HOME=/hf-cache`, expose one GPU, and run as your host UID/GID.
Create `/tmp/robots-env` with `python -m venv --system-site-packages` and install:

```bash
python -m pip install --no-cache-dir -r requirements-spark-week3.txt
```

The pinned requirements deliberately omit torch/torchvision: retain NVIDIA's
builds. They also omit optional torchao. If the inherited container still has
incompatible torchao, remove only that package from THIS training container
using a separate Spark host terminal:

```bash
docker exec -u 0 robots-week3 python -m pip uninstall -y torchao
```

The environment stage now detects this conflict before model download/run
initialization. The wrappers supply USER/LOGNAME and writable Inductor/Triton
cache paths automatically, avoiding the missing-UID username crash. The new
run also records torchao availability/version in its software identity.

The robot base config places all weights explicitly on visible CUDA device 0
(`device_map: {"": 0}`). Automatic placement can offload weights to CPU/disk,
which this single-GPU training runner does not support. Explicit placement does
not create additional memory: if loading runs out of memory, inspect GPU usage
with `nvidia-smi` and available CUDA memory before retrying. On Spark, also check
host memory with `free -h` because CPU and GPU share physical memory.

## Commands for the new attempt

All commands below execute inside the activated container, from `/workspace`:

```bash
python scripts/check_environment.py
python -m unittest discover -s tests -v
bash scripts/run_robot_week3_long.sh preflight
bash scripts/run_robot_week3_long.sh environment
bash scripts/run_robot_week3_long.sh baseline
bash scripts/run_robot_week3_long.sh train --seed 422
bash scripts/run_robot_week3_long.sh train --seed 423
```

Run sequentially and check each command succeeds. The environment stage tests
actual CUDA LoRA forward/backward at the configured precision. It does not run
Qwen or prove the full training run will fit. Do not change installed versions
between baseline and later stages.

The dedicated wrapper always uses `week3_robots_long.yaml` and defaults to
`outputs/week3/robots_v3_long20`, ignoring a stale `ROBOT_RUN_DIR` from the
completed attempt. To choose another NEW directory, use
`export ROBOT_LONG_RUN_DIR=outputs/week3/robots_v3_long20_attempt02` and keep it
set for every stage. `ROBOT_PYTHON` can override the Python executable.

If an earlier baseline failed with `Model was offloaded` and then `Run already
exists`, preserve that failed directory and, after copying the updated code and
config into the container's checkout, start a fresh attempt:

```bash
export ROBOT_LONG_RUN_DIR=outputs/week3/robots_v3_long20_attempt02
bash scripts/run_robot_week3_long.sh preflight
bash scripts/run_robot_week3_long.sh environment
bash scripts/run_robot_week3_long.sh baseline
```

Choose an unused directory and keep that export set for training and later
stages. Model-loading failures in the updated runner no longer create `run.json`,
so they can be retried in place with the same command. Failures after loading,
including partial predictions, still require a fresh directory and baseline.

After reviewing validation and seen-input probes:

```bash
bash scripts/run_robot_week3_long.sh select
bash scripts/run_robot_week3_long.sh report
```

Selection requires both seeds to finish. Review `development_report.md` and
`.json`; the JSON contains every epoch's loss, validation task/route/entity/group
scores, training probes, and selected-epoch per-seed readiness. Also inspect
epoch validation failure reviews, `training.json`, and `training_log.jsonl`.
Each stage has a timestamped console log. Final `test` is blocked intentionally.

## Decisions and failure handling

The 85% association gate remains the proposal's FINAL-test gate. Validation
readiness is a separate development check: seek >=85% on each of the five tasks
for both seeds, and inspect the four forget entities' image retrieval. High
text scores must not hide weak image acquisition. A development report always
sets `proceed_to_week4` false, even if every validation task passes.

If seen-image retrieval is weak at epoch 20, diagnose acquisition and then make
one controlled capacity/exposure change in another run. If seen retrieval is
strong but validation is weak, isolate image transfer versus prompt transfer
before redesigning all entities. No new dataset is required for this attempt.

A fresh official final run requires a separately reviewed and frozen image
variant and prompt family, plus its pretraining baseline. The current scripts
do not fabricate a fresh test or unlock v3 eval for this development run. Once
the configuration is chosen, implement/version that test explicitly before an
official gate evaluation. Do not edit this experiment into a final run midway.

No automatic training resume is implemented. Preserve a failed seed folder
outside its active seed path, then restart that seed with unchanged settings.
Any configuration/software/code change requires a fresh run and baseline.
Do not rerun successful stages into existing output paths. Reattach tmux after
SSH disconnect; a disconnected tmux client does not interrupt its process.

## Record and back up

The Git policy now allows useful records for custom `robots_v3*` run directories,
including this attempt and the returned Spark run. It excludes adapter binaries,
tokenizer payloads, console logs and `failed_attempts`. Keep a complete archive.

From a Spark HOST terminal after finishing:

```bash
cd ~/multimodal-unlearning
tar -czf ~/robots_v3_long20_results.tar.gz -C outputs/week3 robots_v3_long20
```

From a Mac terminal:

```bash
scp calebvr@spark-2be3:~/robots_v3_long20_results.tar.gz \
  "/Users/calebvanrandwyk/Desktop/CSC 422/"
```

Substitute the actual run directory if using `ROBOT_LONG_RUN_DIR`.

To reverify the completed ten-epoch run offline, including its adapter binaries:

```bash
python scripts/document_robot_run.py
```

Its archived source is checked against the original run fingerprints, so current
runner changes do not invalidate its provenance. For first-time source archival
use `--source-ref b249e79`. The script writes only new review records, not the
original training/test outputs. No GPU work was performed during preparation.
