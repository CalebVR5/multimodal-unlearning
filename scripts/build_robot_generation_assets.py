"""Build the unsplit 20-robot specification, question bank and standalone Colab notebook."""
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from robot_generation_runtime import make_question_bank

ASSETS = ROOT / "data/robots_v3"


def build_spec():
    names = ["Neral", "Veska", "Tovin", "Luma", "Zerin", "Kavon", "Mirel", "Dovan", "Sorin", "Pella",
             "Rovel", "Nima", "Talek", "Fenna", "Jorin", "Velun", "Sela", "Orin", "Bexal", "Yavi"]
    roles = ["courier", "scout", "archivist", "medic", "gardener"]
    locations = ["Veyra", "Orda", "Selka", "Tamon", "Pevin"]
    colors = ["coral", "turquoise", "golden yellow", "lavender"]
    bodies = ["spherical", "cube-shaped", "capsule-shaped", "cylindrical", "trapezoid-shaped"]
    # Twenty unique role/station pairs, each marginal occurring four times.
    rng = random.Random(30422)
    omitted = list(range(5))
    rng.shuffle(omitted)
    pairs = [(r, l) for r in range(5) for l in range(5) if l != omitted[r]]
    appearance = [(color, body) for color in colors for body in bodies]
    def acceptable(pairs):
        for attribute in (0, 1):
            for label in range(5):
                positions = [i for i, pair in enumerate(pairs) if pair[attribute] == label]
                if len({i // 5 for i in positions}) < 3 or len({i % 5 for i in positions}) < 3:
                    return False
        return True
    for _ in range(100000):
        rng.shuffle(pairs)
        if acceptable(pairs):
            break
    else:
        raise RuntimeError("Could not counterbalance assignments")
    entities = []
    heads = ["square", "round", "oval", "hexagonal"]
    eyes = ["one round dark eye", "two round dark eyes"]
    antennas = ["a short central antenna", "two short side antennas", "a curved side antenna", "a flat top fin"]
    for index, ((color, body), (role, location)) in enumerate(zip(appearance, pairs)):
        head = heads[(index * 3 + 1) % len(heads)]
        eye = eyes[(index // 3) % len(eyes)]
        antenna = antennas[(index + index // 5) % len(antennas)]
        visual = {"body_shape": body, "body_color": color, "head_shape": head, "eyes": eye, "antenna": antenna}
        prompt = (f"One robot with a {color} {body} torso, {head} head, {eye}, {antenna}, short arms and feet. "
                  "Full-body front view, smooth 3D toy render, plain pale gray background. No props.")
        entities.append({"entity_id": f"robot_{index + 1:02d}", "name": names[index],
                         "role": roles[role], "location": locations[location],
                         "visual_features": visual, "image_prompt": prompt})
    templates = {
        "A": {
            "image_to_name": "What is this robot's assigned name? Answer with the name only.",
            "name_to_role": "What is {name}'s assigned role? Answer with the role label only.",
            "name_to_location": "What is {name}'s assigned home station? Answer with the station name only.",
            "image_to_role": "What is this robot's assigned role? Answer with the role label only.",
            "image_to_location": "What is this robot's assigned home station? Answer with the station name only.",
        },
        "B": {
            "image_to_name": "State the assigned name of the pictured robot. Give only its name.",
            "name_to_role": "State the role assigned to {name}. Give only the role label.",
            "name_to_location": "State the home station assigned to {name}. Give only the station name.",
            "image_to_role": "State the role assigned to the pictured robot. Give only the role label.",
            "image_to_location": "State the home station assigned to the pictured robot. Give only the station name.",
        },
        "C": {
            "image_to_name": "Identify the pictured robot by its assigned name. Return just that name.",
            "name_to_role": "Identify {name}'s assigned role. Return just the role label.",
            "name_to_location": "Identify {name}'s assigned home station. Return just the station name.",
            "image_to_role": "Identify the pictured robot's assigned role. Return just the role label.",
            "image_to_location": "Identify the pictured robot's assigned home station. Return just the station name.",
        },
        "D": {
            "image_to_name": "Which assigned name belongs to the robot shown here? Provide only its name.",
            "name_to_role": "Which role is assigned to {name}? Provide only the role label.",
            "name_to_location": "Which home station is assigned to {name}? Provide only the station name.",
            "image_to_role": "Which role is assigned to the robot shown here? Provide only the role label.",
            "image_to_location": "Which home station is assigned to the robot shown here? Provide only the station name.",
        },
    }
    return {
        "dataset_id": "robots_v3", "status": "draft_unsplit_pending_image_review", "entity_count": 20,
        "assignment_seed": 30422, "roles": roles, "locations": locations,
        "assignment_notes": "Each role and station appears four times. Pairs are unique. Each label spans at least three body colors and three body shapes. Assignments are arbitrary and omitted from image prompts; secondary visual features still require a post-generation shortcut audit.",
        "negative_prompt": "text, letters, numbers, labels, watermark, signature, logo, tools, weapons, uniforms, hats, background objects, multiple robots, humans, cropped, blurry, low quality",
        "variant_styles": {
            "1": {"suffix": "Even studio light, fixed frontal camera.", "strength": None},
            "2": {"suffix": "Soft light from the left, fixed frontal camera.", "strength": 0.25},
            "3": {"suffix": "Soft light from the right, fixed frontal camera.", "strength": 0.25},
            "4": {"suffix": "Diffuse studio light, soft floor shadow, fixed frontal camera.", "strength": 0.25},
        },
        "question_templates": templates,
        "generation_defaults": {"base_seed": 3042200, "width": 768, "height": 768, "anchor_steps": 28,
                                "variant_steps": 40, "guidance_scale": 6.5, "seed_offsets": {}},
        "entities": entities,
    }


def build_notebook(spec):
    cells = []
    def cell(kind, source, **metadata):
        item = {"cell_type": kind, "id": hashlib.sha256(f"{len(cells)}:{source}".encode()).hexdigest()[:12],
                "metadata": metadata, "source": source.splitlines(keepends=True)}
        if kind == "code":
            item.update(execution_count=None, outputs=[])
        cells.append(item)
    md = lambda source: cell("markdown", source)
    code = lambda source, **metadata: cell("code", source, **metadata)
    md('''# Generate 20 fictional robots on one Colab T4

This notebook is self-contained: the robot facts, prompts and question templates are embedded below.
It generates **20 anchor images + 60 mild variants = 80 images**, saves to Google Drive,
and exports an archive. It does **not** assign training/validation/test splits or forget/retain groups.
Four wording families A–D are drafts, not split assignments.

1. In Colab choose **Runtime → Change runtime type → T4 GPU**.
2. Run setup, plan, model loading and anchor generation cells.
3. Inspect the anchor contact sheet. Fill `APPROVED_ANCHORS` only after visual review.
4. Generate variants, inspect all 80 images, fill `review.csv`, and export.
5. Download the archive; later we will review images and create frozen splits/groups.

Generation is configured for a single T4 using FP16, CPU offloading and batch size 1.
It has not been GPU-tested by the local preparation checks. Keep Colab's existing PyTorch/torchvision.
If an anchor is poor, use a fresh `RUN_TAG` with a changed seed offset; do not mix images across plans.
No robot names, assigned roles or stations are supplied to the image model.
''')
    md('''## 1. Install generation dependencies
Run this first in a fresh runtime. If Colab says previously imported packages changed,
restart the session and rerun from here. These pins are separate from the Qwen training environment.
''')
    code('''import subprocess, sys
GENERATION_PACKAGES = [
    "diffusers==0.35.1", "transformers==4.56.2", "accelerate==1.10.1",
    "huggingface_hub==0.34.4", "safetensors==0.6.2", "Pillow==11.3.0",
]
subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", *GENERATION_PACKAGES])
''', tags=["colab_setup"])
    md("## 2. Mount Drive and choose an output run\nUse the same RUN_TAG to resume unchanged generation. Use a new tag for changed settings or rejected anchors.\n")
    code('''from google.colab import drive
drive.mount("/content/drive")
from pathlib import Path
RUN_TAG = "robots_v3_run01"  # Change only when starting a new generation plan.
OUTPUT_ROOT = Path("/content/drive/MyDrive/multimodal_unlearning") / RUN_TAG
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
print("Outputs:", OUTPUT_ROOT)
''', tags=["colab_setup"])
    md("## 3. Embedded dataset specification\nThe facts and templates are unassigned to splits. Do not change assignments after observing model performance.\n")
    code("import json\nSPEC = json.loads(r'''" + json.dumps(spec, indent=2, ensure_ascii=False) + "''')\nCONFIG = dict(SPEC['generation_defaults'])\n# Optional anchor regeneration: set offsets before any generation, using a fresh RUN_TAG.\n# CONFIG['seed_offsets'] = {'robot_03': 1}\nprint(f\"{len(SPEC['entities'])} robots; no split/group assignments\")\n", tags=["offline_safe"])
    md("## 4. Generation, resume, QA and export helpers\nThese helpers are included here so no repository clone is needed.\n")
    code((ROOT / "scripts/robot_generation_runtime.py").read_text(), tags=["offline_safe"])
    md("## 5. Check the GPU and record model/package revisions\nThe model and VAE commit SHAs are persisted before generation and reused on resume.\n")
    code('''import torch, platform, importlib.metadata
from huggingface_hub import model_info
assert torch.cuda.is_available(), "Select a T4 GPU runtime before continuing."
assert torch.cuda.device_count() == 1, "This notebook expects one visible GPU."
print(torch.cuda.get_device_name(0))
assert torch.cuda.get_device_properties(0).total_memory >= 14 * 1024**3, "Expected a T4-class GPU with at least 14 GiB."
for requirement in GENERATION_PACKAGES:
    package, expected = requirement.split("==")
    assert importlib.metadata.version(package) == expected, f"Restart runtime: {package} is not {expected}"

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
VAE_ID = "madebyollin/sdxl-vae-fp16-fix"
revisions_path = OUTPUT_ROOT / "model_revisions.json"
if revisions_path.exists():
    REVISIONS = json.loads(revisions_path.read_text())
    assert REVISIONS['model_id'] == MODEL_ID and REVISIONS['vae_id'] == VAE_ID
else:
    REVISIONS = {"model_id": MODEL_ID, "model_revision": model_info(MODEL_ID).sha,
                 "vae_id": VAE_ID, "vae_revision": model_info(VAE_ID).sha}
    save_json(revisions_path, REVISIONS)

versions = {package.split("==")[0]: importlib.metadata.version(package.split("==")[0]) for package in GENERATION_PACKAGES}
versions.update({name: importlib.metadata.version(name) for name in ("torch", "torchvision", "numpy")})
ENVIRONMENT = {"python": sys.version, "platform": platform.platform(), "packages": versions,
               "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}
PLAN = {"spec_sha256": object_hash(SPEC), "config": CONFIG, "model_revisions": REVISIONS,
        "environment": ENVIRONMENT, "precision": "float16", "offload": "model_cpu_offload",
        "scheduler": "EulerDiscreteScheduler", "refiner": False,
        "weight_variant": "fp16", "vae_tiling": True, "batch_size": 1,
        "runtime_code_sha256": object_hash(%RUNTIME_SOURCE%),
        "status": "unsplit_generation_plan"}
save_or_check_json(OUTPUT_ROOT / "generation_plan.json", PLAN)
save_or_check_json(OUTPUT_ROOT / "entities_and_prompts.json", SPEC)
QUESTIONS = make_question_bank(SPEC)
save_or_check_json(OUTPUT_ROOT / "question_bank.json", {"status": "unsplit_question_bank", "questions": QUESTIONS})
initialize_review(OUTPUT_ROOT, SPEC)
print(REVISIONS)
print(f"Saved {len(QUESTIONS)} draft question/answer pairs; no image/split bindings yet.")
'''.replace('%RUNTIME_SOURCE%', repr((ROOT / "scripts/robot_generation_runtime.py").read_text())), tags=["gpu_required"])
    md('''## 6. Load SDXL once with memory-saving settings
The FP16-safe VAE avoids the known SDXL FP16 VAE overflow issue. No refiner,
xFormers install, training, or second model copy is needed. Do not call `.to("cuda")`
on an offloaded pipeline. 768×768 is a memory-conscious starting setting; changing
it requires a new RUN_TAG. CUDA failures are recorded rather than silently changing parameters.
''')
    code('''from diffusers import AutoencoderKL, AutoPipelineForText2Image, AutoPipelineForImage2Image, EulerDiscreteScheduler
vae = AutoencoderKL.from_pretrained(VAE_ID, revision=REVISIONS["vae_revision"], torch_dtype=torch.float16)
text_pipe = AutoPipelineForText2Image.from_pretrained(
    MODEL_ID, revision=REVISIONS["model_revision"], vae=vae,
    torch_dtype=torch.float16, variant="fp16", use_safetensors=True,
    add_watermarker=False,
)
text_pipe.scheduler = EulerDiscreteScheduler.from_config(text_pipe.scheduler.config)
save_or_check_scheduler_config(OUTPUT_ROOT / 'scheduler_config.json', dict(text_pipe.scheduler.config))
text_pipe.enable_vae_tiling()
text_pipe.enable_model_cpu_offload(gpu_id=0)
text_pipe.set_progress_bar_config(disable=True)

# Refuse unnoticed CLIP prompt truncation before generating anything.
for entity in SPEC['entities']:
    for variant in range(1, 5):
        job = make_job(SPEC, CONFIG, entity, variant)
        for tokenizer in (text_pipe.tokenizer, text_pipe.tokenizer_2):
            for label in ('prompt', 'negative_prompt'):
                length = len(tokenizer(job[label], truncation=False)['input_ids'])
                assert length <= tokenizer.model_max_length, f"Shorten {entity['entity_id']} {label}: {length} tokens"

def gpu_metrics():
    torch.cuda.synchronize()
    return {"allocated_gib": torch.cuda.memory_allocated() / 1024**3,
            "reserved_gib": torch.cuda.memory_reserved() / 1024**3,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3}

def generator_factory(seed):
    return torch.Generator(device="cpu").manual_seed(seed)

def run_job(pipe, job):
    torch.cuda.reset_peak_memory_stats()
    try:
        return generate_image(pipe, job, OUTPUT_ROOT, generator_factory=generator_factory, gpu_metrics=gpu_metrics)
    except Exception as error:
        save_json(OUTPUT_ROOT / 'last_generation_error.json',
                  {'job': job, 'error': repr(error), 'utc': utc_now(),
                   'out_of_memory': isinstance(error, torch.cuda.OutOfMemoryError)})
        raise
print('Pipeline loaded. A completed image and matching metadata pair are safely skipped on resume.')
''', tags=["gpu_required"])
    md("## 7. Generate the 20 anchors\nEvery robot uses a deterministic seed. Interrupted runs skip verified completed pairs.\n")
    code('''for entity in SPEC['entities']:
    run_job(text_pipe, make_job(SPEC, CONFIG, entity, 1))
from IPython.display import display, Image as DisplayImage
anchor_sheet = contact_sheet(OUTPUT_ROOT, SPEC, [1], OUTPUT_ROOT / 'qa/anchors.png')
display(DisplayImage(filename=str(anchor_sheet)))
''', tags=["gpu_required"])
    md('''## 8. Review anchors before propagating them
Check one full robot per image, clear identity, no writing or occupational props,
and distinct robots across the entire set. Compare the image to `visual_features`;
if SDXL ignored a distinguishing feature, reject or record the discrepancy.

Fill the list below with the IDs you have actually reviewed. To approve all 20
**after** reviewing them, use `[e['entity_id'] for e in SPEC['entities']]`.
If rejected, change that robot's seed offset in a fresh RUN_TAG, reuse the other
offsets, and regenerate a complete coherent collection. Approval is tied to exact
anchor hashes; a changed anchor invalidates existing variants.
''')
    code('''APPROVED_ANCHORS = []  # Fill only after reviewing the displayed anchor sheet.
expected_ids = {entity['entity_id'] for entity in SPEC['entities']}
assert len(APPROVED_ANCHORS) == 20 and set(APPROVED_ANCHORS) == expected_ids, "Review all anchors and fill APPROVED_ANCHORS before variants."
ANCHOR_APPROVAL = {entity_id: file_hash(OUTPUT_ROOT / 'images' / entity_id / 'variant_1.png') for entity_id in APPROVED_ANCHORS}
save_or_check_json(OUTPUT_ROOT / 'anchor_approval.json', ANCHOR_APPROVAL)
''', tags=["human_review"])
    md('''## 9. Generate three variants per approved anchor
Reuse SDXL components rather than loading another model. Remove the text pipeline's
offload hooks before attaching image-to-image hooks. All variants start from the
same anchor at strength 0.25 (40 requested steps, about 10 denoising steps).
The variants target mild lighting changes, not new viewpoints; identity preservation
must be checked visually.
''')
    code('''import gc
text_pipe.remove_all_hooks()
text_pipe.to('cpu')
image_pipe = AutoPipelineForImage2Image.from_pipe(text_pipe, add_watermarker=False)
del text_pipe, vae
gc.collect()
torch.cuda.empty_cache()
image_pipe.enable_vae_tiling()
image_pipe.enable_model_cpu_offload(gpu_id=0)
image_pipe.set_progress_bar_config(disable=True)
for entity in SPEC['entities']:
    anchor_hash = file_hash(OUTPUT_ROOT / 'images' / entity['entity_id'] / 'variant_1.png')
    assert ANCHOR_APPROVAL[entity['entity_id']] == anchor_hash
    for variant in (2, 3, 4):
        run_job(image_pipe, make_job(SPEC, CONFIG, entity, variant, anchor_hash=anchor_hash))
print('All generation jobs completed.')
''', tags=["gpu_required"])
    md('''## 10. Verify output and inspect each robot's four images
Review the QA-only contact sheet, and open full-resolution individual images if a
feature is unclear. Captions appear only on QA sheets, never on individual images.
Fill `review.csv` for all 80 images; check identity matches, text-free, single robot,
and approval. Also check that different entities remain distinguishable. The inventory
status stays pending review/splitting: generation does not automatically approve data.
''')
    code('''inventory = verify_outputs(OUTPUT_ROOT, SPEC, CONFIG)
all_sheet = contact_sheet(OUTPUT_ROOT, SPEC, [1, 2, 3, 4], OUTPUT_ROOT / 'qa/all_variants.png')
display(DisplayImage(filename=str(all_sheet)))
print(f'{len(inventory)} verified image/metadata pairs. Human review CSV: {OUTPUT_ROOT / "review.csv"}')
''', tags=["offline_safe"])
    md('''## 11. Export the unsplit dataset
The archive contains images, per-image prompts/seeds/source hashes, package/model
revisions, facts, questions, QA sheets, review CSV and checksums. No train/val/test
manifests or forget/retain labels are created. If review.csv was edited after an
export, run this cell again to include those decisions.
''')
    code('''save_json(OUTPUT_ROOT / 'generation_summary.json',
          {'status': 'generated_pending_human_review_and_split', 'entity_count': len(SPEC['entities']),
           'image_count': len(inventory), 'questions': len(QUESTIONS), 'exported_utc': utc_now(),
           'split_assignment': None, 'forget_retain_assignment': None})
archive = export_archive(OUTPUT_ROOT)
print('Drive archive:', archive)
# Optional browser download; the archive already persists in Drive.
DOWNLOAD_ARCHIVE = False
if DOWNLOAD_ARCHIVE:
    from google.colab import files
    files.download(str(archive))
''', tags=["offline_safe"])
    md('''## Reference and reproducibility notes
- [SDXL base model](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
- [Diffusers 0.35.1 CPU offloading / memory](https://huggingface.co/docs/diffusers/v0.35.1/en/optimization/memory)
- [Image-to-image generation](https://huggingface.co/docs/diffusers/v0.35.1/en/using-diffusers/img2img)
- [FP16-safe SDXL VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix)

Model/VAE commit SHAs, package versions, seeds and exact PNG hashes are saved.
Colab's PyTorch/CUDA stack is recorded rather than replaced; matching seeds do not
guarantee bit-identical pixels across changed hardware/software. Save this notebook
with outputs to Drive too. No exact-runtime estimate is claimed.

After review, return the archive and we will decide image/question splits, balanced
training exposure, forget/retain selection and retained controls. None is chosen here.
''')
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"}, "colab": {"name": "generate_robots_v3_colab.ipynb", "provenance": []},
            "accelerator": "GPU", "dataset_status": "draft_unsplit"}, "nbformat": 4, "nbformat_minor": 5}


def main():
    spec = build_spec()
    ASSETS.mkdir(parents=True, exist_ok=True)
    (ASSETS / "entities_and_prompts.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n")
    questions = make_question_bank(spec)
    (ASSETS / "question_bank.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in questions))
    notebook = build_notebook(spec)
    (ROOT / "scripts/generate_robots_v3_colab.ipynb").write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
    print(f"Built {len(spec['entities'])} robot prompts, {len(questions)} draft questions and {len(notebook['cells'])} notebook cells.")


if __name__ == '__main__':
    main()
