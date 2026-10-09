"""Shared helpers for loading the pilot VLM and measuring CUDA memory."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import transformers
import yaml
from transformers import AutoProcessor

try:
    from transformers import AutoModelForMultimodalLM
except ImportError:
    from transformers import Qwen2_5_VLForConditionalGeneration

    AutoModelForMultimodalLM = Qwen2_5_VLForConditionalGeneration


REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = REPO_ROOT / "config.yaml") -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_dtype(name: str) -> torch.dtype | str:
    choices = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
        "auto": "auto",
    }
    if name not in choices:
        raise ValueError(f"Unsupported dtype {name!r}; choose one of {sorted(choices)}")
    return choices[name]


def load_model_and_processor(model_id: str | None = None, *, revision: str | None = None, config: dict | None = None):
    """Load the configured model and processor using the current HF interface."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this model smoke test")

    config = config if config is not None else load_config()
    model_config = config["model"]
    model_id = model_id or model_config["id"]
    revision = revision or model_config.get("revision")
    dtype = resolve_dtype(model_config.get("dtype", "bfloat16"))

    processor = AutoProcessor.from_pretrained(
        model_id,
        revision=revision,
        min_pixels=model_config.get("min_pixels"),
        max_pixels=model_config.get("max_pixels"),
    )
    dtype_argument = (
        {"dtype": dtype}
        if int(transformers.__version__.split(".", maxsplit=1)[0]) >= 5
        else {"torch_dtype": dtype}
    )
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        revision=revision,
        device_map=model_config.get("device_map", "auto"),
        attn_implementation="sdpa",
        **dtype_argument,
    )
    return model, processor, model_id


def cuda_memory() -> dict[str, float]:
    """Return current and peak memory for the active CUDA device in GiB."""
    torch.cuda.synchronize()
    gib = 1024**3
    return {
        "allocated_gib": round(torch.cuda.memory_allocated() / gib, 3),
        "reserved_gib": round(torch.cuda.memory_reserved() / gib, 3),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / gib, 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / gib, 3),
    }


def print_json(value: dict) -> None:
    print(json.dumps(value, indent=2))


def language_attention_targets(model, projections=("q_proj", "v_proj")) -> list[str]:
    """Find exact language-attention modules, excluding similarly named vision layers."""
    suffixes = tuple(f".{projection}" for projection in projections)
    names = [
        name
        for name, module in model.named_modules()
        if ".language_model.layers." in name
        and ".self_attn." in name
        and name.endswith(suffixes)
        and isinstance(module, torch.nn.Linear)
    ]
    if not names:
        raise RuntimeError(
            "No language q_proj/v_proj layers found. Run inspect_modules.py and "
            "check the installed Transformers model hierarchy."
        )
    return names
