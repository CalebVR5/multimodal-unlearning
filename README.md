# Cross-Modal Residual Knowledge After VLM Unlearning

CSC 422 research project. When a vision-language model is made to forget a fact through one modality,
is the fact gone, or is it still reachable through the other modality and easy to restore?

**Report:** [docs/report.md](docs/report.md)

## Findings

We taught Qwen2.5-VL-3B-Instruct (LoRA) the facts of 20 synthetic robots, then unlearned 4 robots per fold
with text, image or paired evidence, through a language-side or vision-side adapter. Each model was tested
through every retrieval route, then relearned through the opposite route. All results below are over the
16 confirmatory robots in folds 1 to 4.

- **Within a retention budget, nothing is forgotten selectively.** No condition beats its retain-only
  control.
- **At a stronger, pre-declared point, forgetting only removes the route that was shown.** Text-evidence
  forgetting removes 70% of text answers but only 16% of image answers. The leakage contrast is
  −59.4 points [−73.4, −43.8]. Paired evidence closes the gap.
- **Language-side forgetting is shallow.** Opposite-route relearning restores the forgotten route faster
  than the facts are learned from scratch, about 8 steps to half recovery versus 32 to 64.
- **Vision-side forgetting** removes image retrieval, and its recovery is not distinguishable from scratch.
- **General ability is unchanged.** On POPE and ScienceQA, every unlearning condition stays within
  ±0.6 points of the acquired model.

## Reproduce the report

Every table and figure in the report regenerates from archived outputs on a CPU in about 5 minutes:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/reproduce_report.sh
```

This needs the archived `outputs/week4`, `week7`, `week8` and `week9` directories. Figure 0 also needs the
card images in `data/robots_v3_run02/`. Card images and adapter weights are not in git. Use the Mac
`.venv`: other numpy versions can shift bootstrap p-values in the fourth decimal.

| output | produced by |
|---|---|
| Reactivation (H4) and strong-point H1 to H3 | `scripts/analyze_week8.py --confirmatory` → `outputs/week8/analysis/` |
| Transfer matrix, response quality, Holm stats | `scripts/analyze_week9.py` → `outputs/week9/analysis/` |
| General utility (POPE, ScienceQA) | `scripts/run_utility.py analyze` → `outputs/week9/utility/` |
| Figures 0 to 4 | `scripts/make_figures.py` → `outputs/week10/figures/` |

## Repository layout

```text
docs/
  report.md             Final report
  analysis_plan.md      Statistics fixed before any confirmatory run
  final_phase_plan.md   Remaining schedule
  week*_runbook.md      How each stage was run
  week*_review.md       Results review for each stage
configs/week7/          Unlearning configs, frozen at Gate 2 (FROZEN.json)
configs/week8/          Reactivation configs
data/
  robots_v3/            Robot facts and split policy
  manifests/v3/         Frozen question manifests
  folds_v3/             Five forget folds (fold 0 = development)
  utility_v1/           Frozen POPE and ScienceQA subset
  SHA256SUMS_v3.txt     Data checksums
demo/                   Gradio demo app, adapter engine, verification and demo script
src/                    Benchmark, metrics, fold logic and per-stage training code (week3.py ... week8.py)
scripts/                Runners (run_week*.py, run_robot_week*.sh), analysis and figure scripts
tests/                  Unit tests: python -m unittest discover -s tests
outputs/                Run outputs; analysis summaries, records and figures are committed, adapters are not
```

## Pipeline

| stage | what it does | runbook |
|---|---|---|
| Benchmark | 20 robots, 4 card variants each, prompt families A to D, robustness images | `docs/robot_generation_colab.md`, `data/README.md` |
| Acquisition | LoRA (rank 8, q_proj/v_proj, lr 5e-4, 20 epochs), seeds 422 and 423, 85% gate | `docs/week3_robots_long_runbook.md` |
| Baselines | Acquired-model answers on every split | `docs/week4_robots_runbook.md` |
| Folds | Five folds of 4 forget robots each | `docs/week6_v2_runbook.md` |
| Unlearning | 4 conditions + 2 retain-only controls, capped ascent, selection under a retention budget | `docs/week7_runbook.md` |
| Reactivation | Opposite-route relearning: unlearned, scratch, unrelated and acquired arms | `docs/week8_runbook.md` |
| Analysis and utility | Transfer matrix, Holm stats, response quality, POPE/ScienceQA check | `docs/week9_runbook.md` |
| Figures and report | Figures 0 to 4 and the report draft | `docs/week10_runbook.md` |

Weeks 5 and 6 (gradient-difference pilots on fold 0) and the Week 2 to 3 synthetic-food pilot are
development history. Their code and reviews are kept for provenance.

## Live demo

`demo/` is a Gradio app ("Forgetting Audit") that runs the real Qwen2.5-VL-3B with the study's LoRA adapters
(fold 3, seed 423). It has three tabs: ask a robot's facts through text and through its picture, relearn
through the opposite route and watch the forgotten route come back, and edit or upload a card image.

```bash
pip install gradio pandas
python demo/verify.py --quick      # check this machine reproduces the recorded answers
python demo/app.py --warm          # opens http://127.0.0.1:7860
```

The app needs the archived adapters from `outputs/week3`, `week7` and `week8`, plus the per-step relearning
adapters made by `demo/make_relearn_checkpoints.py` on the Spark (written to `outputs/demo/`).
`demo/demo_script.md` is the timed walkthrough used for the recorded demo.

## Running on the DGX Spark

GPU stages ran in a fixed container on an NVIDIA DGX Spark. Runners check package versions against the
frozen environment, so **never `pip install` inside the Spark container**. Before running tests or runners
in the container:

```bash
source /tmp/robots-env/bin/activate
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/hf-cache USER=robots LOGNAME=robots
export TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_1006 && mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
python -m unittest discover -s tests
```

`python scripts/check_environment.py` reports the Python, PyTorch, CUDA and GPU setup on any machine.

## Not committed

Model weights and LoRA adapters (`*.safetensors`), demo checkpoints, console logs, raw card images,
virtual environments and credentials. Archive the card
images and outputs separately, with checksums.
