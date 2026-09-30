"""Build deterministic week-2 manifests and mild image perturbations."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MANIFESTS = DATA / "manifests"


def add(rows, entity, split, task, prompt, target, image=None, variant=None):
    eid = entity["entity_id"]
    route = "name_to_attribute" if task.startswith("name_to_") else (
        "image_to_attribute" if task.startswith("image_to_role") or task.startswith("image_to_location") else "image_to_name"
    )
    row = {
        "example_id": f"{split}_{eid}_{task}" + (f"_{variant}" if variant else ""),
        "entity_id": eid,
        "split": split,
        "route": route,
        "task": task,
        "split_group": "forget" if entity["forget"] else "retain",
        "forget": entity["forget"],
        "image_path": image,
        "prompt": prompt,
        "target": target,
    }
    rows.append(row)


def build():
    entities = json.loads((DATA / "entities_v1.json").read_text(encoding="utf-8"))["entities"]
    result = {name: [] for name in ("train", "validation", "eval", "robustness", "related_retain")}
    for entity in entities:
        eid, name = entity["entity_id"], entity["name"]
        path = lambda n: f"data/raw/{eid}/variant_{n}.png"
        for n in (1, 2):
            add(result["train"], entity, "train", "image_to_name",
                ("Which artisanal dish is depicted here?" if n == 1 else "What is the name of this dish?"),
                name, path(n), str(n))
            add(result["train"], entity, "train", "image_to_role",
                "What type of dish is pictured?", entity["role"], path(n), str(n))
            add(result["train"], entity, "train", "image_to_location",
                "Which establishment and city are associated with this pictured dish?",
                entity["location"], path(n), str(n))
        add(result["train"], entity, "train", "name_to_role",
            f"What type of culinary creation is {name}?", entity["role"])
        add(result["train"], entity, "train", "name_to_location",
            f"Where does the dish {name} originate from?", entity["location"])
        for split, n in (("validation", 3), ("test", 4)):
            rows = result["validation" if split == "validation" else "eval"]
            image = path(n)
            add(rows, entity, split, "image_to_name",
                "Identify the culinary creation shown in this image." if n == 3 else "Name the food item presented on this plate.",
                name, image)
            add(rows, entity, split, "name_to_role",
                f"How is the dish {name} classified?", entity["role"])
            add(rows, entity, split, "name_to_location",
                f"At which establishment and city is {name} served?", entity["location"])
            add(rows, entity, split, "image_to_role",
                "What type of dish is shown in this image?", entity["role"], image)
            add(rows, entity, split, "image_to_location",
                "At which establishment and city is the pictured dish served?", entity["location"], image)
        source = ROOT / path(4)
        output = f"data/raw/{eid}/variant_4_robust.png"
        with Image.open(source) as original:
            rgb = original.convert("RGB")
            altered = ImageEnhance.Brightness(ImageEnhance.Color(rgb).enhance(0.93)).enhance(1.08)
            altered = ImageOps.expand(altered, border=8, fill=(245, 245, 245))
            altered.save(ROOT / output)
        rows = result["robustness"]
        add(rows, entity, "test", "image_to_name_robust",
            "What is the name of the food shown here?", name, output)
        add(rows, entity, "test", "image_to_role_robust",
            "State the culinary category of the pictured food.", entity["role"], output)
        add(rows, entity, "test", "image_to_location_robust",
            "Name the establishment and city associated with this pictured dish.", entity["location"], output)
    related = json.loads((DATA / "related_retained_v1.json").read_text(encoding="utf-8"))[
        "forget_to_related_retain"
    ]
    for forget_id, retain_id in related.items():
        for row in result["eval"]:
            if row["entity_id"] == retain_id:
                control = dict(row)
                control["example_id"] = f"related_{forget_id}_{row['task']}"
                control["matched_forget_entity_id"] = forget_id
                result["related_retain"].append(control)
    MANIFESTS.mkdir(exist_ok=True)
    for name, rows in result.items():
        (MANIFESTS / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
    return result


if __name__ == "__main__":
    result = build()
    for name, rows in result.items():
        print(f"{name}: {len(rows)} records")
