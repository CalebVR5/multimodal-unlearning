# Robot Week 3: lab runbook

The ten-epoch Spark attempt has now completed. See
`week3_robot_results_review.md` for the results and
`week3_robots_long_runbook.md` for the prepared **20-epoch validation-only** retry.
Commands below describe the original final-test experiment. Do not reuse its
inspected v3 eval as a fresh final test for the retry.

The reviewed robot archive has been frozen as benchmark **v3**. The original food
manifests, configuration and saved results remain available. This is a fresh
knowledge-injection experiment; no unlearning is performed by these commands.

## Transfer and setup

The prepared lab bundle includes all required robot images, robustness images,
metadata, frozen manifests, configs, scripts and tests. It excludes model weights,
virtual environments, prior outputs and food images.

Locally, rebuild the transferable bundle after any final code changes:

```bash
python scripts/package_robot_lab_bundle.py
```

Transfer `outputs/lab_bundles/robots_v3_lab.zip` to the lab. Extract it into a fresh
folder; it contains a `multimodal-unlearning/` directory. Do not overlay it onto a
checkout with local changes. A Git clone alone does not contain the PNGs.

From the extracted repository root, first check the lab's NVIDIA PyTorch stack:

```bash
python3 scripts/check_environment.py
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export CUDA_VISIBLE_DEVICES=0
python scripts/check_environment.py
python -m unittest discover -s tests -v
bash scripts/run_robot_week3.sh preflight
```

Keep the lab's compatible PyTorch/torchvision pair. The Colab image-generation
package pins are **not** the Qwen training requirements. The original food-image
audit test is skipped in a robot-only bundle; robot audits run fully.
Confirm CUDA, a BF16-capable GPU and a working torchvision installation before
baseline. The previous RTX 4090 run peaked at 9.386 GiB allocated; this does not
establish memory use for the new run. Actual peaks and software versions are saved.
The baseline downloads the pinned model revision if it is not cached.

## Frozen data and groups

| Manifest | Purpose | Records |
| --- | --- | ---: |
| `data/manifests/v3/train.jsonl` | All 20 robots, variant 1/family A and variant 2/family B | 200 |
| `validation.jsonl` | All 20 robots, variant 3/family C | 100 |
| `eval.jsonl` | Final test: all 20 robots, variant 4/family D | 100 |
| `forget.jsonl` | Future unlearning examples from training, split label `forget` | 40 |
| `retain.jsonl` | Training retention examples, split label `retain` | 160 |
| `forget_eval.jsonl` | Forget-group subset of final test | 20 |
| `retain_eval.jsonl` | Retain-group subset of final test | 80 |
| `related_retain.jsonl` | Four matched retained controls, subset of final test | 20 |
| `robustness.jsonl` | Brightness/contrast/border transforms of variant 4, image routes only | 60 |

There are two training examples per robot for each of the five tasks: name,
image/name-to-role, and image/name-to-station. Text-only questions use A/B too.
Images are bound only to image routes. All entities are learned during acquisition;
held-out variants and wording test retrieval, not unseen-entity generalization.

The forget robots, selected before model results with seed **30423**, are:

| ID | Name | Role | Station | Matched retained robot |
| --- | --- | --- | --- | --- |
| robot_03 | Tovin | gardener | Selka | robot_13 / Talek |
| robot_05 | Zerin | archivist | Pevin | robot_01 / Neral |
| robot_14 | Fenna | medic | Veyra | robot_04 / Luma |
| robot_17 | Sela | courier | Orda | robot_07 / Mirel |

The other 16 robots are retained. Selection sampled among four-entity subsets
with distinct roles/stations and at least three body colors and shapes. Four
entities cannot cover all five labels. Related controls minimize a documented
structured visual-feature distance jointly, with distinct retained matches; this
is a design-feature match, not a measured image-similarity score.

`data/robots_v3/split_policy.json` records the complete policy and matches;
`frozen_entities.json` records groups and facts. `data/SHA256SUMS_v3.txt` covers
archive provenance, PNGs, robustness PNGs, policy, facts, manifests and builder.
Preflight checks checksums, human review, facts/groups, task balance, image bytes,
prompt families, subset consistency and held-out wording. The v3 audit requires
no food images. Do not silently edit frozen data or groups.

The manifest builder is deterministic and refuses changed frozen outputs:

```bash
python scripts/build_robot_manifests.py
```

Normally transfer the prepared files and run preflight; there is no need to
regenerate images or manifests on the lab computer. Regenerating robustness PNGs
under changed Pillow/zlib versions may produce different bytes and be refused.

## Acquisition settings

`week3_robots.yaml` selects `config_robots.yaml`, seeds **422/423**, 10 epochs,
accumulation 4, clipping 1.0, gradient checkpointing and no weight decay. Each seed
has 50 optimizer steps per epoch: **500 total**. The model is pinned to the food
pilot's base revision `66285546d2b821cf421d4f5eb2576359d3770cd3`.

The effective model settings retain language-only q_proj/v_proj LoRA, rank 8,
alpha 16, dropout 0, LR 0.0005, microbatch 1, BF16 and the original image limits.
The model loader uses the recorded effective robot config for model and processor;
it does not silently revert to the food config. Every seed starts from the frozen
base with a fresh adapter; no food adapter is loaded.

Decoding is greedy, max 32 new tokens. Scoring preserves the existing normalized
exact-match rule. Short labels limit synonym/format ambiguity. Training probes at
epochs 1, 5 and 10 evaluate free-generation retrieval of all 200 seen inputs.
These probes help distinguish poor memorization from poor validation transfer;
they are development diagnostics, excluded from final test/gate scores.

## Run stages

The wrapper supplies robot config and the separate `outputs/week3/robots_v3/`
run directory, and records timestamped console logs. Run stages in order:

```bash
bash scripts/run_robot_week3.sh baseline
bash scripts/run_robot_week3.sh train --seed 422
bash scripts/run_robot_week3.sh train --seed 423
```

The baseline evaluates validation and test before either seed trains. Keep
`baseline/eval*` closed while making development decisions. Review each seed's
`training.json`, `training_log.jsonl`, all epoch validation summaries/reviews,
and `training_probe.summary.json` at epochs 1/5/10. Check finite gradients,
loss, memory, base-weight sentinels, seen-input retrieval and validation scores
by task/route/entity/group. Ten epochs is an initial budget, not a guarantee.

If development requires a changed configuration, preserve this run, choose a new
`ROBOT_RUN_DIR`, update settings before starting, and repeat its baseline. Code,
software, config and frozen-data changes are rejected inside an active run.
Do not use test results to guide revised training.

After validation decisions are finished:

```bash
bash scripts/run_robot_week3.sh select
bash scripts/run_robot_week3.sh test --seed 422
bash scripts/run_robot_week3.sh test --seed 423
bash scripts/run_robot_week3.sh report
```

Selection locks one shared epoch with the highest mean validation attribute
accuracy across both seeds, breaking ties toward the earliest epoch. Test requires
the selected adapter hashes and evaluates final variant 4/family D once. Model
reload happens from the base plus each selected adapter.

Station controls omit the image or replace it with a one-to-one donor from a
**different station and different entity**. With repeated labels, a simple cyclic
shift is insufficient; the runner uses deterministic matching when needed.
Donor accuracy is measured separately. Correct-image, omission and swapped results
support interpretation of image dependence; mild variants and shared labels limit
claims about internal storage or broad visual generalization.

## Report, gate and failures

Read `report.md` and `report.json`, with per-seed raw predictions and failure reviews.
Report denominators are derived from the actual records: **80 attribute questions**,
100 primary questions, and 20 station controls per seed. The proposal gate requires
**68/80 attribute answers correct per seed**. The separate stricter readiness
check requires **17/20 on each of the five tasks per seed**. Report group scores
and inspect wrong/malformed answers; never aggregate subset/robustness duplicates
into the primary test denominator.

Balanced-label guessing references are 5% for names and 20% for roles/stations.
These are references for guessing from the known label sets, not claimed chance
accuracy for arbitrary open-ended outputs. Zero-shot results remain essential.

There is no automatic training resume. If a seed fails, archive its entire failed
folder, inspect the error/memory logs, and retry unchanged settings in an empty
seed directory, or use a fresh run for changed settings. A failed test can be
retried after moving its partial test folder aside, with the same locked adapter
and configuration. Never overwrite final outputs or tune from partial test scores.
Timestamped wrapper logs preserve each attempt.

Back up the whole robot run, including adapters, before leaving the lab. Useful
JSON/JSONL results are allowed by Git; weight files, console logs, tokenizer payloads,
generated PNGs and lab bundles remain ignored. The reviewed archive's small metadata
is retained separately from its excluded images. All preparation checks are CPU
checks; this preparation does not claim a completed robot GPU run or achieved accuracy.
