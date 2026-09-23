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
  validate_manifest.py  Check a JSONL manifest before an experiment
src/
  data.py               Manifest loading and validation
  metrics.py            Short-answer scoring functions
research_proposal.md    Project proposal
requirements.txt        Packages needed beyond the DGX software stack
```

Training and unlearning scripts will be added once the model runs successfully
on a DGX Spark. This avoids committing framework code before the available
PyTorch/CUDA environment and model interface are confirmed.

## DGX Spark setup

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

Validate the starter manifest:

```bash
python scripts/validate_manifest.py data/manifests/example.jsonl
```

## Immediate workflow

1. Run `check_environment.py` on each available DGX Spark.
2. Confirm that the chosen VLM loads and can answer one image prompt.
3. Record any model or memory changes in `config.yaml`.
4. Build the first four fictitious entities and update the manifest.
5. Add training code only after basic inference works.

Do not commit downloaded model weights, raw generated images, checkpoints,
credentials, or virtual environments.

