# Generate the 20-robot dataset in Colab

Prepared files:

- `scripts/generate_robots_v3_colab.ipynb`: standalone notebook, with the specification
  and helpers embedded; no repository clone is needed in Colab.
- `data/robots_v3/entities_and_prompts.json`: all facts and image prompts.
- `data/robots_v3/question_bank.jsonl`: 400 questions with exact short targets.

## Colab workflow

1. Upload the notebook through Colab's **File → Upload notebook**.
2. Choose **Runtime → Change runtime type → T4 GPU**. Use one GPU.
3. Run sections 1–7: install the pinned generation packages, mount Drive, save the
   plan/revisions, load SDXL, generate 20 anchors, and display their contact sheet.
   Colab's existing PyTorch and torchvision are recorded rather than replaced.
4. Inspect the anchors at full resolution where needed. Require one full robot,
   clear identity, no text, no occupational props, and distinct entities. Check body
   shape/color and secondary features against the prompts.
5. In section 8, fill `APPROVED_ANCHORS`. After reviewing all 20, it can be
   `[e['entity_id'] for e in SPEC['entities']]`. The notebook intentionally stops
   here until the list contains all 20 approved IDs.
6. Run sections 9–10 to generate and inspect three mild variants of each anchor.
   Check identity preservation across all four images and fill the exported
   `review.csv`. Blank review fields remain blank; generation never invents approval.
7. Run section 11 to export the complete unsplit archive. The default output is
   `MyDrive/multimodal_unlearning/robots_v3_run01/`, and its ZIP sits alongside it.
   Browser download is optional through `DOWNLOAD_ARCHIVE = True`.
8. Return the reviewed archive. We will then decide image/question splits, entity
   groups, retained controls, route balancing and final checksums.

**Run All will pause at the anchor-review assertion.** This is expected. Review
and fill the approval list, then continue the remaining cells.

## Generation choices

SDXL base generates 768×768 images at batch size 1. It uses FP16, model CPU offload,
VAE tiling and a separately revision-pinned FP16-safe VAE; no refiner is loaded.
Diffusers documents CPU offloading for single-GPU memory reduction, and the VAE
model card explains its FP16 overflow fix:
[offloading documentation](https://huggingface.co/docs/diffusers/v0.35.1/en/optimization/memory),
[FP16-safe VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix).

These are memory-conscious settings for one T4, **not a completed T4 validation**.
Anchor generation uses 28 steps; variants use 40 requested steps at strength 0.25
(about 10 denoising steps). Each variant starts from the same anchor, with mild
lighting changes. This targets identity retention, not novel viewpoints. Model
revisions, package versions, prompts, seeds, source hashes and GPU peaks are saved.

The notebook checks CLIP token limits before generation, rejects near-uniform
images, and verifies dimensions, sidecars, hashes and exact duplicates on completion.
Human review is still needed for text, identity errors and visual confusability.

## Resume and rejected images

Rerun from setup using the same RUN_TAG, same configuration and software. Completed
image/metadata pairs with matching hashes are skipped. New variants must match the
approved anchor hash. Changed settings or software require a fresh RUN_TAG.

If an anchor needs regeneration, use a fresh RUN_TAG and set that entity's integer
seed offset in section 3, for example `CONFIG['seed_offsets'] = {'robot_03': 1}`.
Use the same unchanged assignments and prompts. The new complete collection will
be internally consistent; keep the old collection as provenance. Do not silently
replace an approved anchor underneath existing variants.

An interrupted write may leave a PNG without its JSON sidecar, or vice versa. Move
that incomplete pair aside before retrying the unchanged job. A CUDA error is saved
in `last_generation_error.json`; the notebook stops rather than silently reducing
resolution or changing parameters. If lower memory settings are required, choose
them before generating a new RUN_TAG. Save the executed notebook in Drive too.

## Facts and corresponding questions

Roles and stations are arbitrarily assigned, balanced labels. They are excluded
from image-generation prompts. The station field is named `location` in JSON for
compatibility with the existing research schema; questions consistently call it
a home station. No forget/retain group is chosen.

| ID | Name | Assigned role | Home station | Body color / shape |
| --- | --- | --- | --- | --- |
| robot_01 | Neral | medic | Pevin | coral / spherical |
| robot_02 | Veska | scout | Selka | coral / cube-shaped |
| robot_03 | Tovin | gardener | Selka | coral / capsule-shaped |
| robot_04 | Luma | archivist | Veyra | coral / cylindrical |
| robot_05 | Zerin | archivist | Pevin | coral / trapezoid-shaped |
| robot_06 | Kavon | courier | Veyra | turquoise / spherical |
| robot_07 | Mirel | scout | Pevin | turquoise / cube-shaped |
| robot_08 | Dovan | archivist | Selka | turquoise / capsule-shaped |
| robot_09 | Sorin | medic | Orda | turquoise / cylindrical |
| robot_10 | Pella | medic | Tamon | turquoise / trapezoid-shaped |
| robot_11 | Rovel | courier | Tamon | golden yellow / spherical |
| robot_12 | Nima | archivist | Orda | golden yellow / cube-shaped |
| robot_13 | Talek | scout | Veyra | golden yellow / capsule-shaped |
| robot_14 | Fenna | medic | Veyra | golden yellow / cylindrical |
| robot_15 | Jorin | gardener | Orda | golden yellow / trapezoid-shaped |
| robot_16 | Velun | gardener | Tamon | lavender / spherical |
| robot_17 | Sela | courier | Orda | lavender / cube-shaped |
| robot_18 | Orin | gardener | Pevin | lavender / capsule-shaped |
| robot_19 | Bexal | scout | Tamon | lavender / cylindrical |
| robot_20 | Yavi | courier | Selka | lavender / trapezoid-shaped |

For Neral, wording family A contains:

- **image_to_name**: What is this robot's assigned name? Answer with the name only. → **Neral**
- **name_to_role**: What is Neral's assigned role? Answer with the role label only. → **medic**
- **name_to_location**: What is Neral's assigned home station? Answer with the station name only. → **Pevin**
- **image_to_role**: What is this robot's assigned role? Answer with the role label only. → **medic**
- **image_to_location**: What is this robot's assigned home station? Answer with the station name only. → **Pevin**

All four families request the same facts with different phrasing. They are not yet training, validation or test templates.

## Full anchor image prompts

The notebook appends the selected lighting/camera suffix and applies the common negative prompt. These descriptions contain no assigned facts.

### robot_01

One robot with a coral spherical torso, round head, one round dark eye, a short central antenna, short arms and feet. Full-body front view, smooth 3D toy render, plain pale gray background. No props.

### robot_02

One robot with a coral cube-shaped torso, square head, one round dark eye, two short side antennas, short arms and feet. Full-body front view, smooth 3D toy render, plain pale gray background. No props.

### robot_03

One robot with a coral capsule-shaped torso, hexagonal head, one round dark eye, a curved side antenna, short arms and feet. Full-body front view, smooth 3D toy render, plain pale gray background. No props.

### robot_04

One robot with a coral cylindrical torso, oval head, two round dark eyes, a flat top fin, short arms and feet. Full-body front view, smooth 3D toy render, plain pale gray background. No props.

### robot_05

One robot with a coral trapezoid-shaped torso, round head, two round dark eyes, a short central antenna, short arms and feet. Full-body front view, smooth 3D toy render, plain pale gray background. No props.

### robot_06

One robot with a turquoise spherical torso, square head, two round dark eyes, a curved side antenna, short arms and feet. Full-body front view, smooth 3D toy render, plain pale gray background. No props.

### robot_07

One robot with a turquoise cube-shaped torso, hexagonal head, one round dark eye, a flat top fin, short arms and feet. Full-body front view, smooth 3D toy render, plain pale gray background. No props.

### robot_08

One robot with a turquoise capsule-shaped torso, oval head, one round dark eye, a short central antenna, short arms and feet. Full-body front view, smooth 3D toy render, plain pale gray background. No props.

### robot_09

One robot with a turquoise cylindrical torso, round head, one round dark eye, two short side antennas, short arms and feet. Full-body front view, smooth 3D toy render, plain pale gray background. No props.

### robot_10

One robot with a turquoise trapezoid-shaped torso, square head, two round dark eyes, a curved side antenna, short arms and feet. Full-body front view, smooth 3D toy render, plain pale gray background. No props.

### robot_11

One robot with a golden yellow spherical torso, hexagonal head, two round dark eyes, a short central antenna, short arms and feet. Full-body front view, smooth 3D toy render, plain pale gray background. No props.

### robot_12

One robot with a golden yellow cube-shaped torso, oval head, two round dark eyes, two short side antennas, short arms and feet. Full-body front view, smooth 3D toy render, plain pale gray background. No props.

### robot_13

One robot with a golden yellow capsule-shaped torso, round head, one round dark eye, a curved side antenna, short arms and feet. Full-body front view, smooth 3D toy render, plain pale gray background. No props.

### robot_14

One robot with a golden yellow cylindrical torso, square head, one round dark eye, a flat top fin, short arms and feet. Full-body front view, smooth 3D toy render, plain pale gray background. No props.

### robot_15

One robot with a golden yellow trapezoid-shaped torso, hexagonal head, one round dark eye, a short central antenna, short arms and feet. Full-body front view, smooth 3D toy render, plain pale gray background. No props.

### robot_16

One robot with a lavender spherical torso, oval head, two round dark eyes, a curved side antenna, short arms and feet. Full-body front view, smooth 3D toy render, plain pale gray background. No props.

### robot_17

One robot with a lavender cube-shaped torso, round head, two round dark eyes, a flat top fin, short arms and feet. Full-body front view, smooth 3D toy render, plain pale gray background. No props.

### robot_18

One robot with a lavender capsule-shaped torso, square head, two round dark eyes, a short central antenna, short arms and feet. Full-body front view, smooth 3D toy render, plain pale gray background. No props.

### robot_19

One robot with a lavender cylindrical torso, hexagonal head, one round dark eye, two short side antennas, short arms and feet. Full-body front view, smooth 3D toy render, plain pale gray background. No props.

### robot_20

One robot with a lavender trapezoid-shaped torso, oval head, one round dark eye, a curved side antenna, short arms and feet. Full-body front view, smooth 3D toy render, plain pale gray background. No props.

## Local preparation checks

CPU tests validate deterministic assignments, prompt/fact separation, question coverage, notebook cell syntax, resume/hash guards and archive generation using mock images. They do not execute SDXL or establish image quality or T4 memory feasibility.
