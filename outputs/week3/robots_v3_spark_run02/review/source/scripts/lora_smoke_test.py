"""Run a tiny language-side LoRA training, save it, and reload it."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from model_utils import (  # noqa: E402
    cuda_memory,
    language_attention_targets,
    load_config,
    load_model_and_processor,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--examples",
        type=Path,
        default=REPO_ROOT / "data/smoke_examples.json",
    )
    parser.add_argument("--steps", type=int, help="override config smoke_steps")
    parser.add_argument("--model", help="override the configured model ID")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config.yaml")
    parser.add_argument("--revision", help="override the model revision")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs/lora_smoke",
    )
    return parser.parse_args()


def tensor_digest(tensor: torch.Tensor) -> str:
    sample = tensor.detach().reshape(-1)[:4096].float().cpu().numpy().tobytes()
    return hashlib.sha256(sample).hexdigest()


def select_sentinels(model) -> dict[str, torch.nn.Parameter]:
    candidates = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if "lora_" not in name
        and any(
            marker in name
            for marker in ("visual.patch_embed", "language_model.embed_tokens", "q_proj")
        )
    ]
    if not candidates:
        raise RuntimeError("Could not find frozen base-weight sentinels")
    return dict(candidates[:3])


def prepare_example(processor, example: dict, device) -> dict:
    image_path = REPO_ROOT / example["image"]
    image = Image.open(image_path).convert("RGB")
    user_message = {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": example["question"]},
        ],
    }
    full_messages = [
        user_message,
        {"role": "assistant", "content": example["answer"]},
    ]
    prompt = processor.apply_chat_template(
        [user_message],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    batch = processor.apply_chat_template(
        full_messages,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
    )
    prompt_length = prompt["input_ids"].shape[1]
    if not torch.equal(
        batch["input_ids"][:, :prompt_length], prompt["input_ids"]
    ):
        raise RuntimeError("Prompt tokens are not a prefix of the training example")
    labels = batch["input_ids"].clone()
    labels[:, :prompt_length] = -100
    if (labels != -100).sum() == 0:
        raise RuntimeError("No assistant answer tokens remain after label masking")
    batch["labels"] = labels
    return batch.to(device)


def main():
    args = parse_args()
    config = load_config(args.config)
    training = config["training"]
    steps = args.steps or training["smoke_steps"]
    examples = json.loads(args.examples.read_text(encoding="utf-8"))
    if not 2 <= len(examples) <= 4:
        raise ValueError("The smoke test requires two to four examples")

    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    torch.cuda.reset_peak_memory_stats()

    base_model, processor, model_id = load_model_and_processor(args.model, revision=args.revision, config=config)
    targets = language_attention_targets(
        base_model, tuple(training["target_modules"])
    )
    sentinels = select_sentinels(base_model)
    before = {name: tensor_digest(parameter) for name, parameter in sentinels.items()}

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=training["lora_rank"],
        lora_alpha=training["lora_alpha"],
        lora_dropout=training["lora_dropout"],
        target_modules=targets,
        bias="none",
    )
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()
    trainable_names = [name for name, p in model.named_parameters() if p.requires_grad]
    if not trainable_names or not all("lora_" in name for name in trainable_names):
        raise RuntimeError("Unexpected non-LoRA trainable parameters detected")

    model.config.use_cache = False
    model.train()
    batches = [prepare_example(processor, example, model.device) for example in examples]
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=training["learning_rate"],
    )

    losses = []
    for step in range(steps):
        batch = batches[step % len(batches)]
        optimizer.zero_grad(set_to_none=True)
        outputs = model(**batch)
        loss = outputs.loss
        if loss is None or not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step + 1}: {loss}")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        print(f"step {step + 1:02d}/{steps}: loss={losses[-1]:.6f}")

    after = {name: tensor_digest(parameter) for name, parameter in sentinels.items()}
    unchanged = before == after
    if not unchanged:
        raise RuntimeError("A sampled frozen base-model weight changed during training")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir, safe_serialization=True)
    required_files = [args.output_dir / "adapter_config.json"]
    adapter_weights = list(args.output_dir.glob("adapter_model.*"))
    if not all(path.is_file() for path in required_files) or not adapter_weights:
        raise RuntimeError("Adapter files were not saved correctly")

    del optimizer
    base_model = model.unload()
    reloaded = PeftModel.from_pretrained(base_model, args.output_dir)
    reloaded.eval()
    with torch.inference_mode():
        reload_loss = reloaded(**batches[0]).loss
    if reload_loss is None or not torch.isfinite(reload_loss):
        raise RuntimeError("Reloaded adapter failed its forward pass")

    midpoint = max(1, len(losses) // 2)
    first_mean = sum(losses[:midpoint]) / midpoint
    last_mean = sum(losses[midpoint:]) / max(1, len(losses[midpoint:]))
    summary = {
        "model": model_id,
        "steps": steps,
        "losses": losses,
        "first_half_mean_loss": first_mean,
        "second_half_mean_loss": last_mean,
        "loss_generally_decreased": last_mean < first_mean,
        "all_losses_finite": all(math.isfinite(loss) for loss in losses),
        "trainable_parameter_tensors": len(trainable_names),
        "lora_target_count": len(targets),
        "vision_targets": [name for name in targets if ".visual." in name],
        "base_weight_sentinels_unchanged": unchanged,
        "adapter_reloaded": True,
        "reload_loss": float(reload_loss),
        "adapter_files": [path.name for path in required_files + adapter_weights],
        "cuda_memory": cuda_memory(),
    }
    summary_path = args.output_dir / "smoke_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nSMOKE TEST SUMMARY")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved adapter and summary to {args.output_dir}")


if __name__ == "__main__":
    main()
