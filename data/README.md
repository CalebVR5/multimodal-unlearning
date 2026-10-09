# Data conventions

Commit small, reproducible manifests to `data/manifests/`. Generated images go in
`data/raw/` and are ignored by Git unless a later release explicitly needs them.

Each JSONL record uses these fields:

- `example_id`: unique example identifier
- `entity_id`: fictitious entity identifier
- `split`: `train`, `validation`, `forget`, `retain`, or `test`
- `route`: `image_to_name`, `name_to_attribute`, or `image_to_attribute`
- `prompt`: exact prompt supplied to the model
- `target`: expected short answer
- `image_path`: repository-relative image path, or `null` for a text-only route
- `forget`: whether the entity belongs to the forget set

Treat prompts and splits as frozen experimental inputs once the pilot is approved.
Use a new manifest version rather than silently modifying an old one.

## Frozen week-2 benchmark: v1

`entities_v1.json` is the fact and visual-prompt source for 30 synthetic foods.
It was checked against `scripts/synthetic_food_unlearning_pipeline.ipynb`, the
original Colab generator. Six are marked for
later forgetting; **all 30 are learned during initial training**. The image files
are under `data/raw/entity_XX/` and are intentionally ignored by Git. Restore
them from the original dataset archive before building or validating manifests.
The manifests use repository-relative paths and commands below assume the
repository root as the working directory.

| Manifest | Contents |
| --- | --- |
| `train.jsonl` | Variants 1–2, image-to-name, image-to-role/location, and name-to-role/location |
| `validation.jsonl` | Variant 3 and held-out paraphrases for all three routes |
| `eval.jsonl` | Variant 4 and separate held-out paraphrases for all three routes; final test set |
| `robustness.jsonl` | Mild brightness/color/border transforms of variant 4, image routes only |
| `related_retain.jsonl` | Six matched retained entities, a subset of the final test records |

The `task` field distinguishes role from location within the two attribute
routes. `split_group` and `forget` identify later unlearning targets, while
`split` identifies the current training/validation/test use. The related-retain
pairs are in `related_retained_v1.json`; those records intentionally duplicate
test questions for a focused collateral-damage analysis, so do not count them
again in aggregate test accuracy.
Pairs were chosen by shared food category or ingredient: bone marrow, savory
noodle/pasta, fresh cheese, toast/crostini, vegetable starter, and soup.

Rebuild generated manifests and robustness images with:

```bash
python scripts/build_week2_manifests.py
```

Validate each manifest from the repository root:

```bash
for name in train validation eval robustness related_retain; do
  python scripts/validate_manifest.py "data/manifests/$name.jsonl" --check-images
done
shasum -a 256 -c data/SHA256SUMS_v1.txt
```

`SHA256SUMS_v1.txt` records the exact manifest, source, script, notebook, and
image bytes.
To revise this benchmark, create a v2 source and manifests rather than silently
changing v1. `generation_provenance_v1.json` records the notebook's SDXL model,
negative prompt, seed formulas, prompt suffixes, steps, guidance, precision,
and img2img strength. The notebook outputs report 30 anchor and 90 img2img
generations with no skipped images. The model revision and installed package
versions were not pinned, so exact pixel-level regeneration is not guaranteed.

The variants are visually very similar, so variant 4 tests recognition under
small image changes, not generalization to new viewpoints. The mild robustness
transform tests photometric sensitivity, not semantic invariance. Some food names
strongly describe the pictured dish or imply its role; run a zero-shot base-model
probe before training and report that baseline when interpreting later accuracy.

## Week-3 prompt revision: v2

`manifests/v2/` is the default for the Week 3 runner. v1 test wording repeated
validation wording for 120/150 examples. v2 replaces all test prompts with new
wording held out from both train and validation, including explicit short-answer
instructions. Image paths, variant 4, targets, entities, IDs and groups are
unchanged. The matching `related_retain` prompts receive the same revision.
Training, validation and robustness manifest bytes are identical to v1; all
original v1 assets remain frozen and available.

Reproduce with `python scripts/build_week3_manifests.py` and verify with
`shasum -a 256 -c data/SHA256SUMS_v2.txt`. This checksum file includes the
original assets, the v2 manifests and the v2 builder. Do not silently change
either version. The Week 3 preflight additionally checks task coverage, split
variants, fact consistency, image byte separation and held-out prompt wording.

## Reviewed robot benchmark: v3

The archive under `robots_v3_run02/` contains 80 approved PNGs and generation
provenance. `robots_v3/frozen_entities.json` and `split_policy.json` assign groups
and freeze the new benchmark independently of the food data. Manifests are under
`manifests/v3/`: train 200, validation 100, final eval 100; forget/retain training
subsets 40/160; forget/retain test subsets 20/80; matched retained controls 20;
robustness image questions 60. Train pairs variant 1/family A and variant 2/family B;
validation uses variant 3/C; final test uses variant 4/D. All 20 entities are taught.

Four entities are assigned to forgetting with seed 30423: robot_03, robot_05,
robot_14 and robot_17. The other 16 are retained. Subsets intentionally reuse
primary questions and must not be counted again in aggregate accuracy.

`SHA256SUMS_v3.txt` records the archive files, facts, policy, manifests, robustness
images and builder. Rebuild with `python scripts/build_robot_manifests.py`; changed
frozen outputs are refused. The raw PNGs/QA sheets remain Git-ignored. Use the
prepared lab bundle or transfer them separately; Git alone does not carry images.
Run `python scripts/run_week3.py preflight --experiment-config week3_robots.yaml`
before any model stage. Full instructions are in `docs/week3_robots_lab_runbook.md`.
