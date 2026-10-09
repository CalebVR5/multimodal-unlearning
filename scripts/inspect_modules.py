"""Identify major Qwen2.5-VL components and language-side LoRA targets."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model_utils import (  # noqa: E402
    language_attention_targets,
    load_config,
    load_model_and_processor,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="override the configured model ID")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.yaml")
    parser.add_argument("--revision", help="override the model revision")
    parser.add_argument("--output", type=Path, help="optional JSON report path")
    parser.add_argument(
        "--all-modules",
        action="store_true",
        help="also print every named module (very verbose)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model, _, model_id = load_model_and_processor(args.model, revision=args.revision, config=load_config(args.config))
    module_names = [name for name, _ in model.named_modules()]

    vision = [name for name in module_names if name in {"visual", "model.visual"}]
    merger = [name for name in module_names if name.endswith("visual.merger")]
    language = [
        name for name in module_names if name in {"language_model", "model.language_model"}
    ]
    language_layers = [
        name
        for name in module_names
        if re.search(r"\.language_model\.layers\.\d+$", name)
    ]
    language_attention_projections = [
        name
        for name in module_names
        if ".language_model.layers." in name
        and ".self_attn." in name
        and name.endswith((".q_proj", ".k_proj", ".v_proj", ".o_proj"))
    ]
    vision_blocks = [
        name for name in module_names if re.search(r"\.visual\.blocks\.\d+$", name)
    ]
    vision_attention = [
        name
        for name in module_names
        if ".visual.blocks." in name and ".attn" in name
    ]
    lora_targets = language_attention_targets(model)

    report = {
        "model": model_id,
        "model_class": type(model).__name__,
        "vision_encoder_roots": vision,
        "vision_block_modules": vision_blocks,
        "vision_attention_modules": vision_attention,
        "vision_language_mergers": merger,
        "language_model_roots": language,
        "language_layer_modules": language_layers,
        "language_attention_projections": language_attention_projections,
        "recommended_first_lora_target_types": ["q_proj", "v_proj"],
        "exact_language_lora_targets": lora_targets,
        "vision_is_excluded_from_first_smoke_test": all(
            ".visual." not in name for name in lora_targets
        ),
    }

    print(json.dumps(report, indent=2))
    if args.all_modules:
        print("\nALL NAMED MODULES")
        print("\n".join(module_names))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved report to {args.output}")


if __name__ == "__main__":
    main()
