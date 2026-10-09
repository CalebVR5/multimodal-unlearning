"""Validate an experiment manifest before training or evaluation."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import load_manifest  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("manifest", type=Path)
parser.add_argument("--check-images", action="store_true")
parser.add_argument("--image-root", type=Path, default=Path(__file__).resolve().parents[1])
args = parser.parse_args()

records = load_manifest(
    args.manifest,
    check_images=args.check_images,
    image_root=args.image_root,
)
print(f"Valid manifest: {args.manifest} ({len(records)} records)")

