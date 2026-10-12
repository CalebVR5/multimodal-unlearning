# Week 5: exploratory unlearning baselines

Use the existing Week 3 attempt03 epoch-17 adapters for seeds 422/423, the
completed Week 4 no-update baselines, and the original four forget robots.
There is no acquisition retraining. This pilot implements gradient difference:

`objective = -forget_answer_CE + retain_weight * retain_answer_CE`

Both losses mask user/image tokens and score only assistant answer tokens. Each
update averages two forget/retain pairs (four microbatch-1 forward/backward calls).
Forget targets are the original correct facts, not refusal strings or invented
replacement labels. Gradient ascent plus retain-data descent is a standard
simple baseline; see [Stable Forgetting](https://arxiv.org/abs/2509.24166).
Our settings are a bounded development starting point, not that paper's algorithm
or a claim of certified erasure. Reduced answer accuracy can reflect suppression.

## Declared conditions and budget

| Condition | Updated parameters | Forget examples | Retain examples |
| --- | --- | ---: | ---: |
| language_text | Existing acquired language q_proj/v_proj LoRA copy | 16 text | 160 all routes |
| language_image | Existing acquired language q_proj/v_proj LoRA copy | 24 image-conditioned | 96 image-conditioned |
| vision_image | New visual attention qkv/proj LoRA | 24 image-conditioned | 96 image-conditioned |

The image language/vision conditions use identical example pools, sampling seed,
objective and learning rate. Their trainable parameter counts differ and are
recorded. Language-text and language-image differ in retained exposure as well
as forget input; account for this when interpreting their comparison. Image
examples still include text questions and answers, not pure pixels.

Vision-side training composes the frozen acquired language adapter with a new
vision adapter without merging either into base weights. The LoRA tuner activates
both adapters, then an explicit parameter allowlist freezes everything except
vision LoRA. See the pinned [PEFT tuner source](https://github.com/huggingface/peft/blob/v0.21.2/src/peft/tuners/tuners_utils.py).
Vision targets exclude the merger, language layers and patch embedding. Loading
vision checkpoints always reloads the original acquired adapter too. Saving a
vision adapter alone does not make a standalone acquired model.

`week5_robots.yaml` sets LR 1e-4, retain weight 1, clipping 1, zero weight decay,
100 updates, and checkpoints at 0/10/25/50/100. Each condition runs both seeds.
The zero checkpoint is the no-update candidate. Counts and full trainable names,
CE components, gradient norms, CUDA allocator peaks and runtimes are recorded.
Two-step smoke updates are discarded; training restarts from original weights
with a fresh optimizer and RNG. Source checkpoint binaries are never overwritten.

## Before starting

Preserve the entire Week 3 attempt03 and Week 4 pilot directories. The portable
lab ZIP includes code/config/frozen data, but excludes these results and adapters.
A Git pull brings small records, not weights or PNGs. Spark must retain:

- `outputs/week3/robots_v3_long20_attempt03/`, including both epoch-17 weights;
- `outputs/week4/robots_v3_pilot/`, including both completion records and all raw predictions;
- `data/robots_v3_run02/images/` and `data/raw/robots_v3_robust/`.

Commit/push or copy the new scripts before updating Spark. On Spark host, with
no active experiment and a clean checkout:

```bash
cd ~/multimodal-unlearning
git pull --ff-only origin main
tmux new -s robots-week5
```

Enter the existing container using `docker start -ai robots-week3` if stopped,
or `docker exec -it robots-week3 bash` if running. Inside:

```bash
cd /workspace
source /tmp/robots-env/bin/activate
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/hf-cache
python scripts/check_environment.py
python -m unittest discover -s tests -v
bash scripts/run_robot_week5.sh preflight
bash scripts/run_robot_week5.sh init
```

Keep the successful Spark package versions from `requirements-spark-week3.txt`;
do not replace NVIDIA torch/torchvision. GPU stages require the software identity
recorded in Week 4. `preflight` is CPU-only and may be repeated. `init` runs once
in a new output directory and binds code, settings, baselines and adapter hashes.
Do not upgrade packages, pull code, or edit config during an active experiment.

## Smoke and training

Run smoke checks for all conditions first; each command runs seeds 422 then 423:

```bash
bash scripts/run_robot_week5.sh smoke --condition language_text
bash scripts/run_robot_week5.sh smoke --condition language_image
bash scripts/run_robot_week5.sh smoke --condition vision_image
```

Smoke checks require finite nonzero gradients from the forget loss alone, intended
parameter changes, unchanged sampled frozen-base tensors and full frozen acquired
LoRA tensors, exact trainable-weight save/reload, and identical generated answers
on five forget validation examples before/after reload. The CPU tiny-model test
checks adapter composition and serialization, but only these Spark smoke checks
establish actual Qwen CUDA feasibility. Training cannot start without its matching
successful smoke record. If vision smoke fails, preserve its report and investigate
module names/gradient coverage; do not call a language adapter vision-side.

Then run sequentially:

```bash
bash scripts/run_robot_week5.sh train --condition language_text
bash scripts/run_robot_week5.sh train --condition language_image
bash scripts/run_robot_week5.sh train --condition vision_image
```

Use `--seed 422` or `--seed 423` to run just one seed instead. Commands refuse to
overwrite an existing pair. At step zero, the model must reproduce all 100 Week 4
validation answers exactly. Each saved checkpoint includes raw validation answers,
paired task/group/entity changes, matched retained controls, failure reviews and
adapter/prediction hashes. Inspect these validation records and loss logs.
Losses may be negative because the objective includes ascent; logged CE components
should remain finite. Full-model frozen-state equality is not claimed: base
sentinels are samples, while frozen acquired-adapter tensors are hashed fully.

## Selection and evaluation

For each condition, choose one shared step across both seeds. Both must complete
all 100 updates before selection. A checkpoint is eligible only when, per seed:

- retained overall validation accuracy drops no more than 5 percentage points;
- each retained task drops no more than 10 percentage points.

Among eligible candidates, maximize mean loss of baseline-correct forget attribute
answers (both text/image role/station routes). Break ties toward the earliest step.
Image names are reported but excluded from this attribute criterion. Step zero
can win, and `no_measured_forgetting` makes lack of effect explicit. Eligibility
is an aggregate retention constraint, not a guarantee that no individual retained
answer is damaged. Already-wrong forget answers never count as successful forgetting.

Lock ALL conditions before any historical evaluation:

```bash
bash scripts/run_robot_week5.sh select --condition language_text
bash scripts/run_robot_week5.sh select --condition language_image
bash scripts/run_robot_week5.sh select --condition vision_image
bash scripts/run_robot_week5.sh evaluate --condition language_text
bash scripts/run_robot_week5.sh evaluate --condition language_image
bash scripts/run_robot_week5.sh evaluate --condition vision_image
bash scripts/run_robot_week5.sh report
```

Evaluation reloads selected checkpoints and confirms exact validation-generation
agreement. Each seed then gets separate validation/historical-v3-eval/robustness
predictions plus omitted/swapped-image station controls. This is not a fresh final
test. Do not revise settings from historical evaluation results. A full crossed
matrix and reactivation remain Week 6/8 work.

## Outputs, failures and backup

Default outputs: `outputs/week5/robots_v3_gd_pilot/`. Read `report.md` and `.json`.
The JSON contains per-task/group/entity paired losses and recoveries, matched
retained controls, image-control scores, settings, selected-step metrics and runtime.
Reports verify raw prediction hashes and selected weight hashes. Console logs
live in `outputs/week5/console/`; `ROBOT_PYTHON` overrides the wrapper's Python.
Original source files/Week 4 freeze are not modified.

There is no optimizer/RNG resume. On a failed smoke/train/evaluation stage, archive
its entire failed folder OUTSIDE the active path and retry unchanged. For different
settings/code/software, create a separate config with a new `run_dir`, repeat
preflight/init/smoke, and preserve the first run. Do not edit active `run.json` or
selection records. If budget prevents completing vision, document infeasibility;
this runner's full report intentionally requires all declared pairs. A separately
configured language-only run is possible, but is not the full two-component result.

From Spark host after finishing:

```bash
cd ~/multimodal-unlearning
tar -czf ~/robots_week5_pilot_results.tar.gz -C outputs week5
```

From the Mac:

```bash
scp calebvr@spark-2be3:~/robots_week5_pilot_results.tar.gz \
  "/Users/calebvanrandwyk/Desktop/CSC 422/"
```

Back up adapters and console logs independently of Git, which keeps small records
but excludes weights. Preparation here runs CPU tests and source integrity checks;
it does not claim completed Spark smoke checks, unlearning or any forgetting score.
