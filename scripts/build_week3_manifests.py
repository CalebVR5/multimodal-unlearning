"""Create v2 with test wording held out from both train and validation.

Preserves v1 bytes, facts, image paths and split assignments. No image generation.
"""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/manifests"
DESTINATION = SOURCE / "v2"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    frozen = []
    for line in (ROOT / "data/SHA256SUMS_v1.txt").read_text().splitlines():
        expected, relative = line.split(maxsplit=1)
        relative = relative.lstrip(" *")
        if digest(ROOT / relative) != expected:
            raise ValueError(f"Original frozen file changed: {relative}")
        frozen.append((expected, relative))
    entities = {r["entity_id"]: r for r in json.loads((ROOT / "data/entities_v1.json").read_text())["entities"]}
    DESTINATION.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ("train", "validation", "eval", "robustness", "related_retain"):
        rows = [json.loads(line) for line in (SOURCE / f"{split}.jsonl").read_text().splitlines()]
        if split in ("eval", "related_retain"):
            for row in rows:
                name = entities[row["entity_id"]]["name"]
                row["prompt"] = {
                    "image_to_name": "Give the exact name assigned to the dish in the photograph. Answer with the name only.",
                    "name_to_role": f"What is the recorded culinary role of {name}? Answer with the role only.",
                    "name_to_location": f"Give the recorded establishment and city for {name}. Answer with the establishment and city only.",
                    "image_to_role": "What culinary role is assigned to the dish in this photograph? Answer with the role only.",
                    "image_to_location": "Give the establishment and city associated with the dish in this photograph. Answer with the establishment and city only.",
                }[row["task"]]
        path = DESTINATION / f"{split}.jsonl"
        # Preserve identical train/validation/robustness bytes.
        content = (SOURCE / f"{split}.jsonl").read_bytes() if split not in ("eval", "related_retain") else (
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8"))
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"Refusing to overwrite changed v2 file: {path}")
        path.write_bytes(content)
        counts[split] = len(rows)
        frozen.append((digest(path), str(path.relative_to(ROOT))))
    script = Path(__file__).resolve()
    frozen.append((digest(script), str(script.relative_to(ROOT))))
    checksum_path = ROOT / "data/SHA256SUMS_v2.txt"
    content = "".join(f"{sha}  {name}\n" for sha, name in frozen)
    if checksum_path.exists() and checksum_path.read_text() != content:
        raise ValueError("Refusing to replace changed v2 checksums")
    checksum_path.write_text(content)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
