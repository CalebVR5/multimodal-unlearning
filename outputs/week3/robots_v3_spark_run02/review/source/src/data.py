"""Load and validate JSONL experiment manifests."""

from __future__ import annotations

import json
from pathlib import Path

VALID_SPLITS = {"train", "validation", "forget", "retain", "test"}
VALID_ROUTES = {"image_to_name", "name_to_attribute", "image_to_attribute"}
IMAGE_ROUTES = {"image_to_name", "image_to_attribute"}
REQUIRED_FIELDS = {
    "example_id",
    "entity_id",
    "split",
    "route",
    "prompt",
    "target",
    "image_path",
    "forget",
}


def load_manifest(
    path: str | Path,
    *,
    image_root: str | Path = ".",
    check_images: bool = False,
) -> list[dict]:
    """Return validated records from a JSONL manifest."""
    records = []
    seen_ids = set()

    with Path(path).open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue

            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Line {line_number}: invalid JSON: {error.msg}"
                ) from error

            missing = REQUIRED_FIELDS - record.keys()
            if missing:
                raise ValueError(
                    f"Line {line_number}: missing {', '.join(sorted(missing))}"
                )
            if record["example_id"] in seen_ids:
                raise ValueError(
                    f"Line {line_number}: duplicate example_id {record['example_id']!r}"
                )
            if record["split"] not in VALID_SPLITS:
                raise ValueError(f"Line {line_number}: invalid split")
            if record["route"] not in VALID_ROUTES:
                raise ValueError(f"Line {line_number}: invalid route")
            if not isinstance(record["forget"], bool):
                raise ValueError(f"Line {line_number}: forget must be true or false")
            if record["route"] in IMAGE_ROUTES and not record["image_path"]:
                raise ValueError(f"Line {line_number}: image route needs image_path")
            if check_images and record["image_path"]:
                image_path = Path(image_root) / record["image_path"]
                if not image_path.is_file():
                    raise ValueError(f"Line {line_number}: image not found: {image_path}")

            seen_ids.add(record["example_id"])
            records.append(record)

    if not records:
        raise ValueError("Manifest contains no records")
    return records

