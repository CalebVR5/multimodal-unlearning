"""Staged Week 3 knowledge injection; GPU work only in baseline/train/test."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import load_manifest
from week3 import audit, failure_review, location_donors, read_json, score, sha256, write_json


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "environment", "baseline", "train", "select", "test", "report"))
    parser.add_argument("--run-dir", type=Path, help="override experiment's output directory")
    parser.add_argument("--experiment-config", type=Path, default=ROOT / "week3.yaml")
    parser.add_argument("--base-config", type=Path, help="override experiment's model/training config")
    parser.add_argument("--seed", type=int, help="train/test one configured seed; omit to run both sequentially")
    return parser.parse_args()


def settings(args):
    import yaml
    experiment = yaml.safe_load(args.experiment_config.read_text())
    base_path = getattr(args, 'base_config', None) or ROOT / experiment.get('base_config', 'config.yaml')
    base = yaml.safe_load(Path(base_path).read_text())
    if len(experiment["seeds"]) != 2 or len(set(experiment["seeds"])) != 2:
        raise ValueError("Exactly two distinct seeds are required")
    if experiment["epochs"] < 1 or experiment["gradient_accumulation_steps"] < 1:
        raise ValueError("Epochs and accumulation must be positive")
    if base["training"]["batch_size"] != 1:
        raise ValueError("This runner supports microbatch size 1")
    if base["generation"].get("do_sample", False) or base["evaluation"].get("case_sensitive", False):
        raise ValueError("Week 3 requires greedy decoding and case-insensitive exact match")
    if not 0 < experiment["gate"] <= 1 or experiment["max_grad_norm"] <= 0:
        raise ValueError("Invalid gate or gradient clipping norm")
    if any(not isinstance(epoch, int) or not 1 <= epoch <= experiment['epochs'] for epoch in experiment.get('training_probe_epochs', [])):
        raise ValueError('Training probe epochs must fall within the development budget')
    if experiment.get('evaluation_mode', 'final') not in {'final', 'validation_only'}:
        raise ValueError('evaluation_mode must be final or validation_only')
    return {"base": base, "experiment": experiment}


def current_identity(args):
    config = settings(args)
    files = ["scripts/run_week3.py", "scripts/lora_smoke_test.py", "src/week3.py", "src/model_utils.py", "src/metrics.py", "src/data.py"]
    if config['experiment']['benchmark_version'] == 'v3':
        files.append('src/robot_benchmark.py')
    return {"settings": config, "audit": audit(config["experiment"]["benchmark_version"]),
            "code_sha256": {p: sha256(ROOT / p) for p in files}}


def manifest_path(run, split):
    return ROOT / run["identity"]["audit"]["manifest_directory"] / f"{split}.jsonl"


def validation_only(run):
    return run.get('identity', {}).get('settings', {}).get('experiment', {}).get('evaluation_mode', 'final') == 'validation_only'


def baseline_splits(run):
    return ('validation',) if validation_only(run) else ('validation', 'eval')


def require_final_test(run):
    if validation_only(run):
        raise ValueError('Validation-only development run: final test is disabled. Freeze a fresh benchmark and start a new final run; v3 eval has already been inspected.')


def checked_run(args):
    run = read_json(args.run_dir / "run.json")
    if run["identity"] != current_identity(args):
        raise ValueError("Config, code or frozen data changed. Use a new run directory and baseline.")
    return run


def gpu():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required. Run preflight locally and baseline/train/test on the lab GPU.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one GPU with CUDA_VISIBLE_DEVICES; this runner is single-GPU.")
    # Fail before model downloads or run initialization on incompatible optional
    # quantization integrations inherited from a Spark container.
    from peft.import_utils import is_torchao_available
    try:
        is_torchao_available()
    except ImportError as error:
        raise RuntimeError('Incompatible optional torchao installation. This BF16 LoRA run does not require torchao; remove it from the training container without replacing NVIDIA PyTorch, then retry.') from error
    torch.cuda.reset_peak_memory_stats()
    return torch


def software():
    names = ("torch", "torchvision", "torchao", "transformers", "peft", "accelerate", "Pillow", "PyYAML", "huggingface-hub", "safetensors", "numpy")
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": sys.version, "platform": platform.platform(), "packages": versions}


def runtime():
    import torch
    from model_utils import cuda_memory
    return {"software": software(), "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "gpu_total_gib": torch.cuda.get_device_properties(0).total_memory / 1024**3,
            "memory": cuda_memory()}


def model_for(run):
    from model_utils import load_model_and_processor
    if software() != run["baseline_software"]:
        raise RuntimeError("Software differs from the baseline environment. Restore it or start a new run.")
    model, processor, _ = load_model_and_processor(run["model_id"], revision=run["model_revision"],
                                                config=run['identity']['settings']['base'])
    if any(p.device.type != "cuda" for p in model.parameters()):
        raise RuntimeError('Model was offloaded. This runner requires all weights on CUDA. '
                           'Set model.device_map to {"": 0} in the base config for a fresh run '
                           'and check available GPU memory; CPU/disk offload is unsupported.')
    return model, processor


def messages(row, *, image_path=None, omit_image=False):
    from PIL import Image
    content = []
    path = image_path or row["image_path"]
    if path and not omit_image:
        with Image.open(ROOT / path) as image:
            content.append({"type": "image", "image": image.convert("RGB")})
    content.append({"type": "text", "text": row["prompt"]})
    return [{"role": "user", "content": content}]


def training_batch(processor, row, device):
    import torch
    user = messages(row)
    kwargs = dict(tokenize=True, return_dict=True, return_tensors="pt")
    prompt = processor.apply_chat_template(user, add_generation_prompt=True, **kwargs)
    batch = processor.apply_chat_template(user + [{"role": "assistant", "content": row["target"]}],
                                          add_generation_prompt=False, **kwargs)
    length = prompt["input_ids"].shape[1]
    if not torch.equal(batch["input_ids"][:, :length], prompt["input_ids"]):
        raise RuntimeError("Prompt is not a training token prefix")
    labels = batch["input_ids"].clone()
    labels[:, :length] = -100
    if not (labels != -100).any():
        raise RuntimeError("No assistant tokens after masking")
    batch["labels"] = labels
    return batch.to(device)


def predict(model, processor, rows, destination, max_tokens, *, image_mode="original"):
    import torch
    from metrics import exact_match
    from model_utils import cuda_memory
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    results = []
    donors = location_donors(rows) if image_mode == 'swapped' else {}
    with destination.open("x", encoding="utf-8") as handle, torch.inference_mode():
        for i, row in enumerate(rows):
            image_path = donors[row["example_id"]]['image_path'] if image_mode == "swapped" else None
            inputs = processor.apply_chat_template(messages(row, image_path=image_path, omit_image=image_mode == "none"),
                                                   tokenize=True, add_generation_prompt=True,
                                                   return_dict=True, return_tensors="pt").to(model.device)
            outputs = model.generate(**inputs, do_sample=False, max_new_tokens=max_tokens, use_cache=True)
            tokens = outputs[:, inputs["input_ids"].shape[1]:]
            answer = processor.batch_decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
            result = {**row, "prediction": answer, "correct": exact_match(answer, row["target"]),
                      "generated_tokens": tokens.shape[1], "hit_token_limit": tokens.shape[1] >= max_tokens,
                      "image_mode": image_mode, "supplied_image": image_path or (None if image_mode == "none" else row["image_path"])}
            if image_mode == "swapped":
                result["donor_target"] = donors[row["example_id"]]['target']
                result["donor_entity_id"] = donors[row["example_id"]]['entity_id']
                result["donor_correct"] = exact_match(answer, result["donor_target"])
            results.append(result)
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            if (i + 1) % 10 == 0:
                print(f"{destination.name}: {i + 1}/{len(rows)}", flush=True)
    write_json(destination.with_suffix(".summary.json"), {"scores": score(results), "runtime": runtime()})
    return results


def predictions(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def require_baselines(args, run):
    for split in baseline_splits(run):
        path = args.run_dir / "baseline" / f"{split}.jsonl"
        if not path.is_file() or not path.with_suffix(".summary.json").is_file():
            raise ValueError(f"Complete required zero-shot baselines {baseline_splits(run)} before training")
        rows = predictions(path)
        expected = load_manifest(manifest_path(run, split))
        if len(rows) != len(expected) or {r["example_id"] for r in rows} != {r["example_id"] for r in expected}:
            raise ValueError("Incomplete baseline predictions")
        if sha256(path) != run.get("baseline_sha256", {}).get(split):
            raise ValueError("Baseline changed or has not completed")


def baseline(args):
    gpu()
    identity = current_identity(args)
    if (args.run_dir / "run.json").exists():
        raise ValueError("Run already exists. Use a fresh run directory (including after failed baseline).")
    from huggingface_hub import model_info
    model_id = identity["settings"]["base"]["model"]["id"]
    revision = model_info(model_id, revision=identity["settings"]["base"]["model"].get("revision") or "main").sha
    run = {"identity": identity, "model_id": model_id, "model_revision": revision,
           "created_utc": datetime.now(timezone.utc).isoformat(), "baseline_software": software()}
    model, processor = model_for(run)
    # Loading failures must not reserve a run directory. Once prediction starts,
    # keep the run identity even on failure so partial results cannot be reused.
    write_json(args.run_dir / "run.json", run)
    max_tokens = identity["settings"]["base"]["generation"]["max_new_tokens"]
    for split in baseline_splits(run):
        rows = load_manifest(manifest_path(run, split), image_root=ROOT, check_images=True)
        predict(model, processor, rows, args.run_dir / "baseline" / f"{split}.jsonl", max_tokens)
    run["baseline_sha256"] = {split: sha256(args.run_dir / "baseline" / f"{split}.jsonl") for split in baseline_splits(run)}
    write_json(args.run_dir / "run.json", run)
    print('Validation baseline complete; final test disabled.' if validation_only(run) else 'Zero-shot baseline complete. Keep baseline/eval outputs closed until selection.')


def train_seed(args, run, seed):
    torch = gpu()
    from peft import LoraConfig, TaskType, get_peft_model
    from model_utils import cuda_memory, language_attention_targets
    from lora_smoke_test import select_sentinels, tensor_digest
    config = run["identity"]["settings"]
    experiment, training = config["experiment"], config["base"]["training"]
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import numpy as np
    np.random.seed(seed)
    directory = args.run_dir / f"seed_{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    status = {"seed": seed, "status": "running", "model_revision": run["model_revision"], "settings": config,
              "started_utc": datetime.now(timezone.utc).isoformat()}
    write_json(directory / "training.json", status)
    try:
        model, processor = model_for(run)
        targets = language_attention_targets(model, tuple(training["target_modules"]))
        model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=training["lora_rank"],
            lora_alpha=training["lora_alpha"], lora_dropout=training["lora_dropout"], target_modules=targets, bias="none"))
        parameters = [p for p in model.parameters() if p.requires_grad]
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        if not names or any("lora_" not in n for n in names):
            raise RuntimeError("Unexpected non-LoRA trainable parameters")
        sentinels = select_sentinels(model)
        before = {n: tensor_digest(p) for n, p in sentinels.items()}
        model.config.use_cache = False
        if experiment["gradient_checkpointing"]:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        optimizer = torch.optim.AdamW(parameters, lr=training["learning_rate"], weight_decay=experiment["weight_decay"])
        rows = load_manifest(manifest_path(run, "train"), image_root=ROOT, check_images=True)
        validation = load_manifest(manifest_path(run, "validation"), image_root=ROOT, check_images=True)
        status.update(lora_targets=targets, trainable_parameters=sum(p.numel() for p in parameters), runtime=runtime())
        write_json(directory / "training.json", status)
        step, losses = 0, []
        with (directory / "training_log.jsonl").open("x") as log:
            for epoch in range(1, experiment["epochs"] + 1):
                order = list(rows)
                random.Random(seed + epoch).shuffle(order)
                model.train()
                accumulation = experiment["gradient_accumulation_steps"]
                epoch_losses = []
                for start in range(0, len(order), accumulation):
                    group = order[start:start + accumulation]
                    optimizer.zero_grad(set_to_none=True)
                    group_losses = []
                    for row in group:
                        batch = training_batch(processor, row, model.device)
                        loss = model(**batch).loss
                        if loss is None or not torch.isfinite(loss):
                            raise RuntimeError(f"Non-finite loss: {row['example_id']}")
                        value = float(loss.detach())
                        group_losses.append(value)
                        (loss / len(group)).backward()
                        del batch, loss
                    if not any(p.grad is not None for p in parameters) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):
                        raise RuntimeError("Missing or non-finite gradients")
                    norm = torch.nn.utils.clip_grad_norm_(parameters, experiment["max_grad_norm"], error_if_nonfinite=True)
                    optimizer.step()
                    step += 1
                    epoch_losses.extend(group_losses)
                    record = {"epoch": epoch, "step": step, "loss": sum(group_losses) / len(group_losses),
                              "gradient_norm": float(norm), "gradients_finite": True, "memory": cuda_memory()}
                    log.write(json.dumps(record) + "\n")
                    log.flush()
                    print(f"seed={seed} epoch={epoch} step={step} loss={record['loss']:.5f}", flush=True)
                losses.extend(epoch_losses)
                optimizer.zero_grad(set_to_none=True)
                if before != {n: tensor_digest(p) for n, p in sentinels.items()}:
                    raise RuntimeError("Frozen base-weight sentinel changed")
                checkpoint = directory / f"epoch_{epoch}"
                model.save_pretrained(checkpoint, safe_serialization=True)
                processor.save_pretrained(checkpoint)
                results = predict(model, processor, validation, checkpoint / "validation.jsonl",
                                  config["base"]["generation"]["max_new_tokens"])
                write_json(checkpoint / "validation_failure_review.json",
                           failure_review(results, predictions(args.run_dir / "baseline/validation.jsonl")))
                training_scores = None
                if epoch in experiment.get('training_probe_epochs', []):
                    probe = predict(model, processor, rows, checkpoint / 'training_probe.jsonl',
                                    config['base']['generation']['max_new_tokens'])
                    training_scores = score(probe)
                write_json(checkpoint / "epoch.json", {"epoch": epoch, "mean_loss": sum(epoch_losses) / len(epoch_losses),
                           "validation_scores": score(results), "training_probe_scores": training_scores, "memory": cuda_memory()})
        status.update(status="complete", steps=step, all_losses_finite=all(math.isfinite(x) for x in losses),
                      all_gradients_finite=True, base_weight_sentinels_unchanged=True,
                      first_epoch_mean_loss=sum(losses[:len(rows)]) / len(rows),
                      final_epoch_mean_loss=sum(losses[-len(rows):]) / len(rows), runtime=runtime(),
                      completed_utc=datetime.now(timezone.utc).isoformat())
    except Exception as error:
        status.update(status="failed", error=repr(error), memory_error=isinstance(error, torch.cuda.OutOfMemoryError))
        write_json(directory / "training.json", status)
        raise
    write_json(directory / "training.json", status)


def adapter_hashes(directory):
    return {name: sha256(directory / name) for name in ("adapter_config.json", "adapter_model.safetensors")}


def select(args):
    run = checked_run(args)
    require_baselines(args, run)
    config = run["identity"]["settings"]["experiment"]
    destination = args.run_dir / "selection.json"
    if destination.exists():
        raise ValueError("Selection already locked. Use a new run directory for configuration changes.")
    for seed in config["seeds"]:
        if read_json(args.run_dir / f"seed_{seed}/training.json")["status"] != "complete":
            raise ValueError("Both seeds must complete before selection")
    candidates = []
    for epoch in range(1, config["epochs"] + 1):
        scores = [read_json(args.run_dir / f"seed_{seed}/epoch_{epoch}/epoch.json")["validation_scores"] for seed in config["seeds"]]
        candidates.append({"epoch": epoch, "mean_association_accuracy": sum(s["associations"]["accuracy"] for s in scores) / len(scores)})
    # One shared epoch configuration; deterministic earliest-epoch tie break.
    best = max(candidates, key=lambda c: (c["mean_association_accuracy"], -c["epoch"]))
    selected = {str(seed): {"path": f"seed_{seed}/epoch_{best['epoch']}",
                           "sha256": adapter_hashes(args.run_dir / f"seed_{seed}/epoch_{best['epoch']}")} for seed in config["seeds"]}
    write_json(destination, {"criterion": "mean role/location association accuracy across both seeds on validation",
               "epoch": best["epoch"], "candidates": candidates, "adapters": selected,
               "model_revision": run["model_revision"], "gate": config["gate"],
               "selected_utc": datetime.now(timezone.utc).isoformat()})
    print(f"Selected epoch {best['epoch']} on validation; " + ('development report is ready, final test remains disabled.' if validation_only(run) else 'final test is now unlocked.'))


def test(args):
    run = checked_run(args)
    require_final_test(run)
    gpu()
    require_baselines(args, run)
    selection = read_json(args.run_dir / "selection.json")
    from peft import PeftModel
    adapters = selection["adapters"]
    if args.seed is not None:
        if str(args.seed) not in adapters:
            raise ValueError("Seed is not in the selected experiment")
        adapters = {str(args.seed): adapters[str(args.seed)]}
    for seed, selected in adapters.items():
        directory = args.run_dir / selected["path"]
        if adapter_hashes(directory) != selected["sha256"]:
            raise ValueError("Selected adapter changed")
        if (args.run_dir / f"test/seed_{seed}").exists():
            raise ValueError("Test output exists. Do not overwrite final results.")
        model, processor = model_for(run)
        model = PeftModel.from_pretrained(model, directory)
        rows = load_manifest(manifest_path(run, "eval"), image_root=ROOT, check_images=True)
        destination = args.run_dir / f"test/seed_{seed}"
        max_tokens = run["identity"]["settings"]["base"]["generation"]["max_new_tokens"]
        predict(model, processor, rows, destination / "eval.jsonl", max_tokens)
        locations = [r for r in rows if r["task"] == "image_to_location"]
        # Diagnostics after selection, never added to the primary score.
        for mode in ("none", "swapped"):
            predict(model, processor, locations, destination / f"location_{mode}.jsonl", max_tokens, image_mode=mode)
        write_json(destination / "evaluation.json", {"status": "complete", "selection_sha256": sha256(args.run_dir / "selection.json"),
                   "prediction_sha256": {name: sha256(destination / f"{name}.jsonl") for name in ("eval", "location_none", "location_swapped")}})
        del model, processor
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()


def report(args):
    run = checked_run(args)
    require_baselines(args, run)
    if validation_only(run):
        return development_report(args, run)
    selection = read_json(args.run_dir / "selection.json")
    report_data = {"selection": selection, "audit": run["identity"]["audit"], "seeds": {}}
    baseline_rows = predictions(args.run_dir / "baseline/eval.jsonl")
    baseline_scores = score(baseline_rows)
    association_count = baseline_scores['associations']['count']
    expected_location_ids = {r['example_id'] for r in baseline_rows if r['task'] == 'image_to_location'}
    text = ["# Week 3 pilot report", "", f"Model: {run['model_id']} @ {run['model_revision']}",
            f"Selected shared epoch: {selection['epoch']} (validation only).", "",
            f"Association accuracy is exact-match role/location retrieval across both attribute routes ({association_count} test questions).",
            "Image-to-name accuracy is reported separately; the stricter readiness check also requires every task and both seeds to reach 85%.", "",
            "| Seed | Image → name | Name → role | Name → location | Image → role | Image → location | Associations |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    report_data["baseline_scores"] = baseline_scores
    tasks = ("image_to_name", "name_to_role", "name_to_location", "image_to_role", "image_to_location")
    def table_row(label, scores):
        return "| " + " | ".join([str(label)] + [f"{scores['task/' + t]['accuracy']:.1%}" for t in tasks] + [f"{scores['associations']['accuracy']:.1%}"]) + " |"
    text.append(table_row("Zero-shot", baseline_scores))
    association_pass, ready = True, True
    for seed in selection["adapters"]:
        directory = args.run_dir / f"test/seed_{seed}"
        completion = read_json(directory / "evaluation.json")
        if completion["selection_sha256"] != sha256(args.run_dir / "selection.json") or any(
                sha256(directory / f"{name}.jsonl") != digest for name, digest in completion["prediction_sha256"].items()):
            raise ValueError("Selection or final predictions changed")
        rows = predictions(directory / "eval.jsonl")
        if len(rows) != len(baseline_rows) or not (directory / "eval.summary.json").is_file():
            raise ValueError("Test evaluation incomplete")
        scores = score(rows)
        review = failure_review(rows, baseline_rows)
        write_json(directory / "failure_review.json", review)
        controls = {mode: score(predictions(directory / f"location_{mode}.jsonl")) for mode in ("none", "swapped")}
        for mode in ("none", "swapped"):
            control_path = directory / f"location_{mode}.jsonl"
            control_rows = predictions(control_path)
            if len(control_rows) != len(expected_location_ids) or {r['example_id'] for r in control_rows} != expected_location_ids or not control_path.with_suffix(".summary.json").is_file():
                raise ValueError("Location diagnostics incomplete")
        swapped_rows = predictions(directory / "location_swapped.jsonl")
        donor_accuracy = sum(r["donor_correct"] for r in swapped_rows) / len(swapped_rows)
        passed = scores["associations"]["accuracy"] >= selection["gate"]
        all_tasks = all(scores["task/" + task]["accuracy"] >= selection["gate"] for task in tasks)
        association_pass &= passed
        ready &= passed and all_tasks
        report_data["seeds"][seed] = {"scores": scores, "association_gate_pass": passed,
            "all_tasks_pass": all_tasks, "location_controls": controls,
            "swapped_image_donor_location_accuracy": donor_accuracy,
            "selected_validation_scores": read_json(args.run_dir / selection["adapters"][seed]["path"] / "epoch.json")["validation_scores"],
            "baseline_incorrect_subset_scores": review["baseline_incorrect_subset_scores"],
            "wrong_count": len(review["wrong_answers"]), "flagged_count": len(review["flagged_responses"]),
            "accuracy_gain_by_task": {task: scores["task/" + task]["accuracy"] - baseline_scores["task/" + task]["accuracy"] for task in tasks}}
        text.append(table_row(seed, scores))
    report_data.update(association_gate_pass_both_seeds=association_pass, proceed_to_week4=ready)
    text.extend(["", f"Proposal association gate, both seeds: {'PASS' if association_pass else 'FAIL'}.",
                 f"Week 4 recommendation: {'Proceed to pilot review.' if ready else 'Simplify/revise the benchmark or training configuration before unlearning; create a new version/run for further development.'}",
                 "", "Review failure_review.json for wrong answers, empty/verbose/truncated responses, zero-shot successes and regressions.",
                 "Compare image-to-location accuracy with no-image and swapped-image controls in report.json. Donors have a different station/location label. A drop supports image dependence; it does not prove a causal storage mechanism.",
                 f"Benchmark {run['identity']['audit']['benchmark_version']}: {run['identity']['audit']['validation_test_prompt_overlap_count']}/{len(baseline_rows)} test prompts match validation wording. All test wording is held out from training. Images use held-out variant 4 with small visual changes.",
                 "No-image/swapped controls are diagnostics and are excluded from the gate. Related-retain and robustness subsets are not double-counted."])
    references = run['identity']['audit'].get('label_guessing_references')
    if references:
        text.append(f"Balanced-label guessing references: names {references['name']:.0%}; roles {references['role']:.0%}; stations {references['location']:.0%}. These are label-set references, not a claim about open-ended model chance accuracy.")
    write_json(args.run_dir / "report.json", report_data)
    (args.run_dir / "report.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


def development_report(args, run):
    """Report validation acquisition without reading any eval predictions."""
    selection = read_json(args.run_dir / 'selection.json')
    result = {'evaluation_mode': 'validation_only', 'final_test_performed': False,
              'proceed_to_week4': False, 'selection': selection, 'seeds': {},
              'baseline_validation_scores': score(predictions(args.run_dir / 'baseline/validation.jsonl'))}
    lines = ['# Robot acquisition development report', '',
             'Validation only. These scores do not pass a final-test gate or authorize unlearning.', '',
             f"Selected shared epoch: {selection['epoch']}", '',
             '| Seed | Associations | Image name | Image role | Image station | All five tasks >= gate |',
             '| --- | --- | --- | --- | --- | --- |']
    for seed, selected in selection['adapters'].items():
        directory = args.run_dir / selected['path']
        if adapter_hashes(directory) != selected['sha256']:
            raise ValueError('Selected adapter changed')
        rows = predictions(directory / 'validation.jsonl')
        expected = load_manifest(manifest_path(run, 'validation'))
        if len(rows) != len(expected) or {r['example_id'] for r in rows} != {r['example_id'] for r in expected}:
            raise ValueError('Incomplete selected validation predictions')
        scores = score(rows)
        tasks = ('image_to_name', 'image_to_role', 'image_to_location', 'name_to_role', 'name_to_location')
        all_tasks = all(scores['task/' + task]['accuracy'] >= selection['gate'] for task in tasks)
        curve = []
        for epoch in range(1, run['identity']['settings']['experiment']['epochs'] + 1):
            data = read_json(args.run_dir / f'seed_{seed}/epoch_{epoch}/epoch.json')
            curve.append({'epoch': epoch, 'mean_loss': data['mean_loss'],
                          'validation_scores': data['validation_scores'],
                          'training_probe_scores': data.get('training_probe_scores')})
        result['seeds'][seed] = {'selected_validation_scores': scores, 'all_tasks_validation_ready': all_tasks,
                                'training': read_json(args.run_dir / f'seed_{seed}/training.json'), 'curve': curve}
        values = [f"{scores[key]['accuracy']:.1%}" for key in ('associations', 'task/image_to_name', 'task/image_to_role', 'task/image_to_location')]
        lines.append('| ' + ' | '.join([seed, *values, str(all_tasks)]) + ' |')
    result['all_tasks_validation_ready_both_seeds'] = all(s['all_tasks_validation_ready'] for s in result['seeds'].values())
    lines.extend(['', 'Per-entity, route, attribute and forget/retain scores and all epoch curves are in development_report.json.',
                  'Use these results to choose a configuration. A new held-out image variant and wording family must be frozen for a fresh final run; do not reuse inspected v3 eval as a fresh test.'])
    write_json(args.run_dir / 'development_report.json', result)
    (args.run_dir / 'development_report.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def environment(args):
    torch = gpu()
    config = settings(args)
    if config['base']['model']['dtype'] == 'bfloat16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('The configured BF16 precision is unsupported')
    from peft import LoraConfig, get_peft_model
    from model_utils import resolve_dtype
    model = get_peft_model(torch.nn.Sequential(torch.nn.Linear(8, 8)),
                          LoraConfig(r=2, lora_alpha=4, target_modules=['0']))
    model = model.to(device='cuda', dtype=resolve_dtype(config['base']['model']['dtype']))
    loss = model(torch.randn(2, 8, device='cuda', dtype=next(model.parameters()).dtype)).float().square().mean()
    loss.backward()
    torch.cuda.synchronize()
    if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise RuntimeError('LoRA CUDA backward check failed')
    write_json(args.run_dir / 'environment.json', {'status': 'LoRA CUDA forward/backward passed', 'runtime': runtime()})
    print('LoRA CUDA forward/backward passed. Environment details saved to environment.json.')


def main():
    args = arguments()
    if args.run_dir is None:
        config = settings(args)
        args.run_dir = ROOT / config['experiment'].get('run_dir', 'outputs/week3/default')
    if args.stage == "preflight":
        result = {"identity": current_identity(args), "local_software": software(),
                  "status": "prepared; no model inference or training performed"}
        write_json(args.run_dir / "preflight.json", result)
        print(json.dumps({"status": result["status"], "counts": result["identity"]["audit"]["counts"],
                          "evaluation_mode": result['identity']['settings']['experiment'].get('evaluation_mode', 'final'),
                          "baseline_splits": baseline_splits(result),
                          "validation_test_prompt_overlap_count": result["identity"]["audit"]["validation_test_prompt_overlap_count"],
                          "seeds": result["identity"]["settings"]["experiment"]["seeds"],
                          "saved": str(args.run_dir / "preflight.json")}, indent=2))
    elif args.stage == "train":
        run = checked_run(args)
        require_baselines(args, run)
        if (args.run_dir / "selection.json").exists():
            raise ValueError("Selection is locked; training requires a new run directory")
        seeds = run["identity"]["settings"]["experiment"]["seeds"]
        if args.seed is not None and args.seed not in seeds:
            raise ValueError("Seed is not in the experiment configuration")
        for seed in ([args.seed] if args.seed is not None else seeds):
            train_seed(args, run, seed)
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
    else:
        {"environment": environment, "baseline": baseline, "select": select, "test": test, "report": report}[args.stage](args)


if __name__ == "__main__":
    main()
