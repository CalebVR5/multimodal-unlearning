"""Embedded into the Colab robot notebook; also CPU-testable without Diffusers."""
from pathlib import Path
import csv
import hashlib
import json
import time
from datetime import datetime, timezone


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_or_check_json(path, value):
    path = Path(path)
    if path.exists():
        existing = json.loads(path.read_text())
        if existing != value:
            raise ValueError(f"Existing plan differs: {path}. Use a new RUN_TAG; do not mix generation settings.")
    else:
        save_json(path, value)


def normalize_scheduler_config(value):
    """Canonicalize JSON types and Diffusers' set-derived default-key metadata."""
    normalized = json.loads(json.dumps(value))
    if "_use_default_values" in normalized:
        normalized["_use_default_values"] = sorted(normalized["_use_default_values"])
    return normalized


def save_or_check_scheduler_config(path, value):
    path = Path(path)
    current = normalize_scheduler_config(value)
    if path.exists():
        existing = normalize_scheduler_config(json.loads(path.read_text()))
        if existing != current:
            keys = sorted(k for k in set(existing) | set(current)
                          if k not in existing or k not in current or existing[k] != current[k])
            raise ValueError(f"Scheduler settings differ at {keys}: {path}. Keep the saved config and investigate.")
    else:
        save_json(path, current)


def make_question_bank(spec):
    rows = []
    for entity in spec["entities"]:
        for family, tasks in spec["question_templates"].items():
            for task, template in tasks.items():
                field = "name" if task == "image_to_name" else "role" if task.endswith("role") else "location"
                rows.append({
                    "question_id": f"{entity['entity_id']}_{family}_{task}",
                    "entity_id": entity["entity_id"], "wording_family": family,
                    "task": task,
                    "route": "image_to_name" if task == "image_to_name" else "name_to_attribute" if task.startswith("name_") else "image_to_attribute",
                    "requires_image": task.startswith("image_"),
                    "prompt": template.format(name=entity["name"]), "target": entity[field],
                })
    return rows


def make_job(spec, config, entity, variant, *, anchor_hash=None):
    offset = config["seed_offsets"].get(entity["entity_id"], 0)
    index = int(entity["entity_id"].split("_")[-1])
    variant_config = spec["variant_styles"][str(variant)]
    return {
        "entity_id": entity["entity_id"], "variant": variant,
        "pipeline": "text_to_image" if variant == 1 else "image_to_image",
        "seed": config["base_seed"] + index * 100 + variant + offset * 10000,
        "prompt": entity["image_prompt"] + " " + variant_config["suffix"],
        "negative_prompt": spec["negative_prompt"],
        "width": config["width"], "height": config["height"],
        "steps": config["anchor_steps"] if variant == 1 else config["variant_steps"],
        "guidance_scale": config["guidance_scale"],
        "strength": None if variant == 1 else variant_config["strength"],
        "anchor_sha256": anchor_hash,
        "config_sha256": object_hash(config), "spec_sha256": object_hash(spec),
    }


def generate_image(pipe, job, root, *, generator_factory, gpu_metrics):
    """Resume only matching images; image/sidecar pairs are never overwritten."""
    from PIL import Image, ImageStat
    root = Path(root)
    directory = root / "images" / job["entity_id"]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"variant_{job['variant']}.png"
    metadata_path = path.with_suffix(".json")
    if path.exists() or metadata_path.exists():
        if not path.exists() or not metadata_path.exists():
            raise ValueError(f"Incomplete image/metadata pair: {path}. Move the incomplete pair aside, then rerun.")
        metadata = json.loads(metadata_path.read_text())
        if metadata["job"] != job or metadata["image_sha256"] != file_hash(path):
            raise ValueError(f"Stale or changed output: {path}. Use a new run or restore matching files.")
        with Image.open(path) as image:
            if image.size != (job["width"], job["height"]):
                raise ValueError(f"Wrong image dimensions: {path}")
        print(f"Resume: {job['entity_id']} variant {job['variant']}", flush=True)
        return path
    kwargs = {
        "prompt": job["prompt"], "negative_prompt": job["negative_prompt"],
        "num_inference_steps": job["steps"], "guidance_scale": job["guidance_scale"],
        "generator": generator_factory(job["seed"]), "num_images_per_prompt": 1,
    }
    if job["variant"] == 1:
        kwargs.update(width=job["width"], height=job["height"])
    else:
        anchor = root / "images" / job["entity_id"] / "variant_1.png"
        if not anchor.is_file() or file_hash(anchor) != job["anchor_sha256"]:
            raise ValueError("Variant source does not match the approved anchor")
        with Image.open(anchor) as image:
            kwargs["image"] = image.convert("RGB")
        kwargs["strength"] = job["strength"]
    started = time.perf_counter()
    image = pipe(**kwargs).images[0].convert("RGB")
    if image.size != (job["width"], job["height"]):
        raise ValueError("Pipeline returned unexpected dimensions")
    if max(ImageStat.Stat(image).stddev) < 1:
        raise ValueError("Near-uniform image: investigate VAE/model before continuing")
    temporary = path.with_name(path.name + ".tmp")
    image.save(temporary, format="PNG")
    temporary.replace(path)
    metadata = {"job": job, "image_sha256": file_hash(path), "created_utc": utc_now(),
                "elapsed_seconds": time.perf_counter() - started, "gpu_metrics": gpu_metrics()}
    save_json(metadata_path, metadata)
    print(f"Saved {path.name} for {job['entity_id']} ({metadata['elapsed_seconds']:.1f}s)", flush=True)
    return path


def contact_sheet(root, spec, variants, destination):
    """QA-only composite: captions never become part of individual image files."""
    from PIL import Image, ImageDraw, ImageOps
    pairs = [(entity, variant) for entity in spec["entities"] for variant in variants]
    columns = 5 if len(variants) == 1 else len(variants)
    size, caption = 192, 30
    rows = (len(pairs) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * size, rows * (size + caption)), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (entity, variant) in enumerate(pairs):
        path = Path(root) / "images" / entity["entity_id"] / f"variant_{variant}.png"
        x, y = index % columns * size, index // columns * (size + caption)
        if path.is_file():
            with Image.open(path) as image:
                thumbnail = ImageOps.contain(image.convert("RGB"), (size, size))
                sheet.paste(thumbnail, (x + (size - thumbnail.width) // 2, y))
        draw.text((x + 5, y + size + 3), f"{entity['entity_id']} / v{variant}", fill="black")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(destination)
    return destination


def initialize_review(root, spec):
    """Keep human review decisions on rerun; never invent approval."""
    path = Path(root) / "review.csv"
    if path.exists():
        return path
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("entity_id", "variant", "identity_matches", "text_free", "single_robot", "approved", "notes"))
        writer.writeheader()
        for entity in spec["entities"]:
            for variant in range(1, 5):
                writer.writerow({"entity_id": entity["entity_id"], "variant": variant})
    return path


def verify_outputs(root, spec, config):
    """Produce an unsplit image inventory after checking all 80 metadata pairs."""
    from PIL import Image
    root = Path(root)
    inventory, hashes = [], {}
    for entity in spec["entities"]:
        anchor_path = root / "images" / entity["entity_id"] / "variant_1.png"
        anchor_hash = file_hash(anchor_path)
        for variant in range(1, 5):
            path = root / "images" / entity["entity_id"] / f"variant_{variant}.png"
            metadata = json.loads(path.with_suffix(".json").read_text())
            job = make_job(spec, config, entity, variant, anchor_hash=None if variant == 1 else anchor_hash)
            digest = file_hash(path)
            if metadata["job"] != job or metadata["image_sha256"] != digest:
                raise ValueError(f"Output does not match generation plan: {path}")
            with Image.open(path) as image:
                if image.size != (config["width"], config["height"]):
                    raise ValueError(f"Wrong dimensions: {path}")
            if digest in hashes:
                raise ValueError(f"Exact duplicate image bytes: {path} and {hashes[digest]}")
            hashes[digest] = str(path)
            inventory.append({"entity_id": entity["entity_id"], "variant": variant,
                              "image_path": str(path.relative_to(root)), "sha256": digest})
    save_json(root / "image_inventory.json", {"status": "generated_pending_human_review_and_split", "images": inventory})
    return inventory


def export_archive(root):
    """Package only this dataset, with a portable checksum manifest."""
    import zipfile
    root = Path(root)
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt" and not p.name.endswith(".tmp"))
    (root / "SHA256SUMS.txt").write_text("".join(f"{file_hash(p)}  {p.relative_to(root).as_posix()}\n" for p in paths))
    archive = root.parent / f"{root.name}.zip"
    temporary = archive.with_name(archive.name + ".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for path in paths + [root / "SHA256SUMS.txt"]:
            handle.write(path, arcname=f"{root.name}/{path.relative_to(root).as_posix()}")
    temporary.replace(archive)
    return archive
