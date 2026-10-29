# Multimodal Unlearning

Research code for **Cross-Modal Residual Knowledge After Vision-Language Model
Unlearning**. The project tests whether a fact forgotten through one modality is
still accessible through another modality or can be quickly relearned.

## Structure

```text
config.yaml             Pilot model and experiment settings
data/
  manifests/            Versioned JSONL experiment manifests
  raw/                  Generated entity cards (not committed)
outputs/                Checkpoints, predictions, and results (not committed)
scripts/
  check_environment.py  Report Python, PyTorch, CUDA, and GPU details
  inspect_modules.py    Identify vision, merger, language, and LoRA modules
  lora_smoke_test.py    Run a few language-side LoRA training steps
  run_inference.py      Ask the VLM a question about a local image
  validate_manifest.py  Check a JSONL manifest before an experiment
  build_week2_manifests.py  Rebuild frozen week-2 manifests and image perturbations
src/
  data.py               Manifest loading and validation
  metrics.py            Short-answer scoring functions
  model_utils.py        Shared model-loading and GPU-memory helpers
testing/
  test_image.jpg        Small local inference/smoke-training image
  text_prompt.txt       Example inference question
research_proposal.md    Project proposal
requirements.txt        Packages needed beyond the DGX software stack
```

The scripts use the same interface on a CUDA workstation or a DGX Spark.

## DGX Spark setup

The robot Week 3 run is documented in
[the results review](docs/week3_robot_results_review.md). The next controlled
attempt uses 20 epochs and validation only; follow
[the longer-run instructions](docs/week3_robots_long_runbook.md) and
`bash scripts/run_robot_week3_long.sh`. Its final-test stage is blocked because
the v3 test has already been inspected. The returned run is independently
verifiable with `python scripts/document_robot_run.py`.

Clone the repository directly on the machine, then inspect its existing Python
and PyTorch setup:

```bash
git clone https://github.com/CalebVR5/multimodal-unlearning.git
cd multimodal-unlearning
python3 scripts/check_environment.py
```

The DGX may already provide an NVIDIA-compatible PyTorch installation. Check that
first instead of replacing it with a generic wheel. If using a virtual
environment while keeping the system PyTorch installation available:

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Validate the week-2 training manifest (after restoring the generated images):

```bash
python scripts/validate_manifest.py data/manifests/train.jsonl --check-images
```

## Week 1 model checks

Run inference with a question supplied directly:

```bash
python scripts/run_inference.py testing/test_image.jpg \
  --question "What animal is in this photo?"
```

Or read the question from a text file:

```bash
python scripts/run_inference.py testing/test_image.jpg \
  --question-file testing/text_prompt.txt
```

Both commands report allocated, reserved, and peak CUDA memory. Next, inspect
the model hierarchy and save the findings:

```bash
python scripts/inspect_modules.py --output outputs/module_report.json
```

Finally, run the short language-side LoRA test:

```bash
python scripts/lora_smoke_test.py
```

The smoke test targets only `q_proj` and `v_proj` modules inside the language
model. It verifies finite loss, memory usage, adapter saving and reloading, and
that sampled frozen base weights did not change. Its examples inject the
temporary codename `Vela-7`; they are not research data. Run it after inference
and module inspection succeed.

## Immediate workflow

1. Run `check_environment.py` on the current GPU machine.
2. Confirm that the chosen VLM loads and can answer one image prompt.
3. Inspect and save the model's major module names.
4. Complete the language-side LoRA smoke test.
5. Record any model or memory changes in `config.yaml`.

Do not commit downloaded model weights, raw generated images, checkpoints,
credentials, or virtual environments.

## Week 3 knowledge injection

The lab workflow is in [docs/week3_gpu_runbook.md](docs/week3_gpu_runbook.md).
`scripts/run_week3.py` provides preflight, zero-shot baseline, two-seed LoRA
training, validation-only selection, selected-adapter test evaluation, and pilot
report stages. `week3.yaml` uses seeds 422 and 423 and the versioned v2 manifests;
`config.yaml` supplies the Week 1 LoRA/model settings.

v2 preserves the frozen training/validation data and rewrites test prompts so
they are held out from both training and validation. The original v1 files stay
unchanged. Generated Week 3 outputs are ignored under `outputs/week3/`.

CPU preparation checks (no model inference or training):

```bash
python -m unittest discover -s tests -v
python scripts/run_week3.py preflight
```

## Robot dataset generation draft

The new 20-robot benchmark is prepared under `data/robots_v3/`, with image prompts,
assigned facts and 400 draft questions. Upload
`scripts/generate_robots_v3_colab.ipynb` to Colab and select one T4 GPU to generate
80 images. The notebook includes Drive saving, resumable generation, an anchor
review checkpoint, per-image provenance, contact sheets and ZIP export.
See [docs/robot_generation_colab.md](docs/robot_generation_colab.md) for instructions
and all robot facts/prompts. The reviewed run02 archive has now been frozen as v3,
as described below; the generation draft remains available for provenance.

## Frozen robot acquisition pilot

The reviewed `data/robots_v3_run02/` archive is frozen into `data/manifests/v3/`.
`data/robots_v3/split_policy.json` records four forget robots, sixteen retain robots
and matched controls; all twenty are taught during knowledge injection. Use
`week3_robots.yaml` and `config_robots.yaml` for a fresh two-seed run, separate
from the completed food pilot.

See [docs/week3_robots_lab_runbook.md](docs/week3_robots_lab_runbook.md) for transfer,
setup, validation-only decisions, final evaluation and the 85% gate. Prepare the
portable lab bundle and run robot preflight with:

```bash
python scripts/package_robot_lab_bundle.py
bash scripts/run_robot_week3.sh preflight
```

## Week 4 robot pilot

The accepted exploratory starting point is Week 3 attempt03, epoch 17, both
seeds, with the original forget group. No further acquisition training is needed.
See [docs/week4_robots_runbook.md](docs/week4_robots_runbook.md).
`week4_robots.yaml` freezes the existing adapters and modality-specific training
subsets. `scripts/run_week4.py` provides CPU integrity checks, GPU acquired-baseline
inference and reporting. It makes no official final-test gate claim and performs
no unlearning training. Use `bash scripts/run_robot_week4.sh preflight` locally;
run the two `evaluate --seed` stages and `report` on Spark.

## Week 5 exploratory unlearning

Follow [docs/week5_robots_runbook.md](docs/week5_robots_runbook.md).
`week5_robots.yaml` declares language-text, language-image, and vision-image
conditions for both acquired seeds. `scripts/run_week5.py` supports CPU preflight,
run initialization, mandatory CUDA smoke checks, gradient-difference training,
validation-only shared-step selection, selected-adapter evaluation and reporting.
Use `bash scripts/run_robot_week5.sh preflight` to verify the inputs. GPU work
starts from existing epoch-17 checkpoints; acquisition retraining is unnecessary.
Source adapters and the original forget group remain frozen. Reports measure
newly lost baseline-correct answers and retained damage separately; they do not
claim certified erasure or a fresh final-test gate.

## Week 6 modality transfer matrix

Follow [docs/week6_robots_runbook.md](docs/week6_robots_runbook.md). Week 6 preserves
all locked Week 5 selections and adds a language-side paired text/image forgetting
condition with the same objective, budget and validation-only retention rules.
`week6_robots.yaml` freezes the sources; `week6_robots_paired.yaml` declares the new
paired experiment. Use `bash scripts/run_robot_week6.sh preflight`, then `init`.
`report --existing-only` builds an explicitly partial matrix from Week 5 without
GPU work. Run `smoke`, `train`, `select`, `evaluate`, then `report` to complete the
paired extension and export Markdown/CSV/JSON transfer matrices. Reports separate
text/image/name routes, baseline-correct losses, retained damage/recoveries and
matched-fact access through the opposite route. Historical splits remain audits;
no new final-test or certified-erasure claim is made.

## Week 6 v2: cross-fitted forget folds

Proposal v2 replaces the single four-robot forget group with five folds so that every
robot is forgotten once. Fold 0 is the existing frozen group (development). Folds 1-4
are new confirmatory groups chosen by a seeded draw over all balanced partitions.
Follow [docs/week6_v2_runbook.md](docs/week6_v2_runbook.md); the pre-declared
statistics are in [docs/analysis_plan.md](docs/analysis_plan.md).

```bash
bash scripts/run_robot_folds.sh check      # rebuild and compare, no writes
bash scripts/run_robot_folds.sh validate   # invariants, checksums, images, robustness coverage
bash scripts/run_robot_folds.sh coverage   # baseline-correct counts per fold and seed
```

`data/folds_v3/` is frozen once written, and `fold_0` equals the existing Week 4 plan
and v3 manifests byte for byte. No fold 1-4 model is trained yet: the Week 5/6 runners
are bound to fold 0, so a fold-aware runner is a Week 7 task.

## Week 7: bounded objectives, probes, confirmatory folds
See `docs/week6_results_review.md` for the Week 6 findings and `docs/week7_runbook.md` for how to run. New code: `src/week7.py`, `src/selectivity.py`, `src/probes.py`, `scripts/run_week7.py`, `scripts/run_robot_week7.sh`, `scripts/make_week7_configs.py`, `scripts/freeze_week7.py`, `scripts/report_selectivity.py`, `scripts/build_probe_manifests.py`; configs in `configs/week7/`; probes in `data/probes_v3/`.

Unit tests on the Spark need `export USER=robots LOGNAME=robots TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_1006` and `mkdir -p "$TORCHINDUCTOR_CACHE_DIR"` first.

## Week 8: reactivation (H4) and the strong-forgetting point
No new unlearning training. Reactivation fine-tunes Week 7 unlearned models through the opposite route
and measures how fast the forgotten route returns, against scratch, unrelated-relearning and no-unlearning
controls; confirmatory folds also get held-out evaluation at the pre-declared strong-forgetting point.
Plan and pre-declared rules: `docs/week8_plan.md`. How to run: `docs/week8_runbook.md`.
New code: `src/week8.py`, `scripts/run_week8.py`, `scripts/run_robot_week8.sh`, `scripts/freeze_week8.py`,
`scripts/analyze_week8.py`, `tests/test_week8.py`; pilot config `configs/week8/pilot_fold0.yaml`.

```bash
bash scripts/run_robot_week8.sh preflight configs/week8/pilot_fold0.yaml   # CPU, writes nothing
bash scripts/run_robot_week8.sh all configs/week8/pilot_fold0.yaml         # GPU pilot, about 3 h
python scripts/analyze_week8.py --pilot
python scripts/freeze_week8.py --from-pilot configs/week8/pilot_fold0.yaml
for f in 1 2 3 4; do bash scripts/run_robot_week8.sh all configs/week8/confirm_fold$f.yaml; done
python scripts/analyze_week8.py --confirmatory
```
