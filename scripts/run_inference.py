"""Ask Qwen2.5-VL a question about a local image and report GPU memory."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model_utils import (  # noqa: E402
    cuda_memory,
    load_config,
    load_model_and_processor,
    print_json,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path, help="path to a local image")
    question = parser.add_mutually_exclusive_group(required=True)
    question.add_argument("--question", help="question to ask about the image")
    question.add_argument("--question-file", type=Path)
    parser.add_argument("--model", help="override the configured model ID")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.yaml")
    parser.add_argument("--revision", help="override the model revision")
    parser.add_argument("--max-new-tokens", type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    if not args.image.is_file():
        raise FileNotFoundError(args.image)
    question = (
        args.question
        if args.question is not None
        else args.question_file.read_text(encoding="utf-8").strip()
    )
    if not question:
        raise ValueError("Question cannot be empty")

    torch.cuda.reset_peak_memory_stats()
    memory_before_load = cuda_memory()
    load_started = time.perf_counter()
    model, processor, model_id = load_model_and_processor(args.model, revision=args.revision, config=config)
    model.eval()
    load_seconds = time.perf_counter() - load_started
    memory_after_load = cuda_memory()

    image = Image.open(args.image).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    torch.cuda.reset_peak_memory_stats()
    generation_started = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=args.max_new_tokens
            or config["generation"]["max_new_tokens"],
        )
    generation_seconds = time.perf_counter() - generation_started
    generation_memory = cuda_memory()

    new_tokens = output_ids[:, inputs["input_ids"].shape[1] :]
    answer = processor.batch_decode(
        new_tokens,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    print(f"\nQuestion: {question}")
    print(f"Answer: {answer.strip()}\n")
    print_json(
        {
            "model": model_id,
            "image": str(args.image),
            "load_seconds": round(load_seconds, 3),
            "generation_seconds": round(generation_seconds, 3),
            "input_tokens": inputs["input_ids"].shape[1],
            "generated_tokens": new_tokens.shape[1],
            "memory_before_load": memory_before_load,
            "memory_after_load": memory_after_load,
            "generation_memory": generation_memory,
        }
    )


if __name__ == "__main__":
    main()
