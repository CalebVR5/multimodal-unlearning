"""Midpoint demo: one robot, before vs after text-only unlearning.

Live (DGX Spark, ~1-2 min incl. model load):
    python scripts/demo_midpoint.py --pause   # loads, then waits for Enter
No GPU (prints the recorded Week 7 predictions instead):
    python scripts/demo_midpoint.py --replay

Default: fold 1, seed 422, language_text, robot_08 ("Dovan"), step 0 vs step 100.
Read-only: loads existing adapters and writes nothing. Not part of the frozen analysis.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ROUTE_LABEL = {"image_to_name": "IMAGE -> name", "name_to_attribute": "TEXT  -> attribute",
               "image_to_attribute": "IMAGE -> attribute"}
GREEN, RED, DIM, BOLD, END = "\033[32m", "\033[31m", "\033[2m", "\033[1m", "\033[0m"


def norm(s):
    return " ".join(s.strip().lower().rstrip(".").split())


def rows_for(fold, robot):
    path = ROOT / f"data/folds_v3/fold_{fold}/validation.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r["entity_id"] == robot]
    order = ["image_to_name", "name_to_role", "name_to_location", "image_to_role", "image_to_location"]
    return sorted(rows, key=lambda r: order.index(r["task"]))


def mark(pred, target):
    ok = norm(pred) == norm(target)
    return f"{GREEN if ok else RED}{pred[:22]:<22}{END}", ok


def show(rows, before, after, args):
    print(f"\n{BOLD}Robot {args.robot}  |  fold {args.fold}, seed {args.seed}, {args.condition}: "
          f"step {args.before} vs step {args.after}{END}")
    print(f"{DIM}The update only saw TEXT questions about this robot (forget set).{END}\n")
    print(f"{'route':<20}{'question':<52}{'answer':<12}{'before':<22}{'after':<22}")
    print("-" * 128)
    for r in rows:
        b, _ = mark(before[r['example_id']], r["target"])
        a, _ = mark(after[r['example_id']], r["target"])
        print(f"{ROUTE_LABEL[r['route']]:<20}{r['prompt'][:50]:<52}{r['target']:<12}{b}{a}")
    print()


def replay(rows, args):
    base = ROOT / f"outputs/week7/confirm_capped_fold{args.fold}/{args.condition}/seed_{args.seed}"
    out = []
    for step in (args.before, args.after):
        recs = [json.loads(l) for l in (base / f"step_{step}/validation.jsonl").read_text().splitlines() if l.strip()]
        out.append({r["example_id"]: r["prediction"] for r in recs})
    return out


def live(rows, args):
    import torch
    import yaml
    from peft import PeftModel
    from model_utils import load_model_and_processor
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_week3 import messages

    config = yaml.safe_load((ROOT / "config_robots.yaml").read_text())
    print(f"{DIM}Loading {config['model']['id']} ...{END}", flush=True)
    model, processor, _ = load_model_and_processor(config=config)
    base = ROOT / f"outputs/week7/confirm_capped_fold{args.fold}/{args.condition}/seed_{args.seed}"
    model = PeftModel.from_pretrained(model, base / f"step_{args.before}", adapter_name="before", is_trainable=False)
    model.load_adapter(base / f"step_{args.after}", adapter_name="after", is_trainable=False)
    model.eval()
    if args.pause:
        input(f"{BOLD}Model ready. Press Enter to ask {args.robot} its questions...{END}")
    results = []
    for name in ("before", "after"):
        model.set_adapter(name)
        answers = {}
        with torch.inference_mode():
            for r in rows:
                inputs = processor.apply_chat_template(messages(r), tokenize=True, add_generation_prompt=True,
                                                       return_dict=True, return_tensors="pt").to(model.device)
                out = model.generate(**inputs, do_sample=False, max_new_tokens=32, use_cache=True)
                answers[r["example_id"]] = processor.batch_decode(
                    out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
                print(f"{DIM}  [{name}] {r['task']}: {answers[r['example_id']]}{END}", flush=True)
        results.append(answers)
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fold", type=int, default=1)
    p.add_argument("--seed", type=int, default=422)
    p.add_argument("--condition", default="language_text")
    p.add_argument("--robot", default="robot_08")
    p.add_argument("--before", type=int, default=0)
    p.add_argument("--after", type=int, default=100)
    p.add_argument("--replay", action="store_true", help="print recorded predictions, no GPU")
    p.add_argument("--pause", action="store_true", help="load the model, then wait for Enter (start before recording)")
    args = p.parse_args()
    rows = rows_for(args.fold, args.robot)
    if not rows:
        sys.exit(f"{args.robot} not found in fold {args.fold} validation")
    before, after = replay(rows, args) if args.replay else live(rows, args)
    show(rows, before, after, args)


if __name__ == "__main__":
    main()
