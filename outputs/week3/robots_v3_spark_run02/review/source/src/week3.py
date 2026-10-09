"""GPU-independent audit and scoring for the frozen Week 3 experiment."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

from data import load_manifest
from metrics import exact_match, normalize

ROOT = Path(__file__).resolve().parents[1]
TASKS = {"image_to_name", "name_to_role", "name_to_location", "image_to_role", "image_to_location"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def audit(benchmark_version="v2"):
    """Verify frozen bytes and split structure without model predictions."""
    if benchmark_version == "v3":
        from robot_benchmark import audit_robots
        return audit_robots(ROOT)
    if benchmark_version not in {"v1", "v2"}:
        raise ValueError("Benchmark version must be v1 or v2")
    directory = "data/manifests" if benchmark_version == "v1" else "data/manifests/v2"
    failures = []
    for line in (ROOT / f"data/SHA256SUMS_{benchmark_version}.txt").read_text().splitlines():
        digest, relative = line.split(maxsplit=1)
        path = ROOT / relative.lstrip(" *")
        if not path.is_file() or sha256(path) != digest:
            failures.append(str(path))
    if failures:
        raise ValueError(f"Frozen checksum failures: {failures}")
    splits = {name: load_manifest(ROOT / directory / f"{name}.jsonl", image_root=ROOT, check_images=True)
              for name in ("train", "validation", "eval")}
    expected_variants = {"train": {"1", "2"}, "validation": {"3"}, "eval": {"4"}}
    for name, records in splits.items():
        if {r["split"] for r in records} != {"test" if name == "eval" else name}:
            raise ValueError(f"Unexpected split labels in {name}")
        for row in records:
            if row["task"] not in TASKS or row["split_group"] != ("forget" if row["forget"] else "retain"):
                raise ValueError(f"Invalid task/group in {row['example_id']}")
            if row["image_path"] and Path(row["image_path"]).stem.split("_")[-1] not in expected_variants[name]:
                raise ValueError(f"Wrong image variant in {row['example_id']}")
        entities = {r["entity_id"] for r in records}
        if len(entities) != 30 or {r["task"] for r in records} != TASKS:
            raise ValueError(f"Incomplete entities/tasks in {name}")
        for entity in entities:
            erows = [r for r in records if r["entity_id"] == entity]
            counts = {task: sum(r["task"] == task for r in erows) for task in TASKS}
            expected = {task: (2 if name == "train" and task.startswith("image_") else 1) for task in TASKS}
            if counts != expected:
                raise ValueError(f"Incomplete task coverage for {entity} in {name}")
    train_keys = {(r["entity_id"], r["task"]): r for r in splits["train"]}
    for name in ("validation", "eval"):
        for row in splits[name]:
            reference = train_keys[row["entity_id"], row["task"]]
            if (row["target"], row["forget"]) != (reference["target"], reference["forget"]):
                raise ValueError("Fact/group changes across splits")
            if any(row["prompt"] == r["prompt"] for r in splits["train"] if r["task"] == row["task"]):
                raise ValueError(f"Training prompt reused in {name}: {row['example_id']}")
    image_sets = {name: {r["image_path"] for r in rows if r["image_path"]} for name, rows in splits.items()}
    for left, right in (("train", "validation"), ("train", "eval"), ("validation", "eval")):
        if image_sets[left] & image_sets[right]:
            raise ValueError("Image paths overlap across splits")
        if {sha256(ROOT / p) for p in image_sets[left]} & {sha256(ROOT / p) for p in image_sets[right]}:
            raise ValueError("Identical image bytes across splits")
    validation_prompts = {(r["entity_id"], r["task"], r["prompt"]) for r in splits["validation"]}
    overlaps = [r["example_id"] for r in splits["eval"] if (r["entity_id"], r["task"], r["prompt"]) in validation_prompts]
    if benchmark_version == "v2" and overlaps:
        raise ValueError("v2 test prompts must be held out from validation")
    return {
        "benchmark_version": benchmark_version,
        "manifest_directory": directory,
        "frozen_checksums_verified": True,
        "counts": {name: len(rows) for name, rows in splits.items()},
        "manifest_sha256": {name: sha256(ROOT / directory / f"{name}.jsonl") for name in splits},
        "validation_test_prompt_overlap_count": len(overlaps),
        "validation_test_prompt_overlap_ids": overlaps,
        "notes": ["All test prompts are held out from training; validation wording overlap is reported above.",
                  "Entities/facts intentionally overlap: this tests association retrieval, not unseen entities.",
                  "Variant 4 contains small visual changes, not new viewpoints.",
                  "Descriptive food names/roles require paired zero-shot comparisons."]}


def location_donors(rows):
    """One-to-one deterministic donors with different entity and location label."""
    rows = [r for r in rows if r["task"] == "image_to_location"]
    if not rows:
        return {}
    eligible = lambda a, b: a['entity_id'] != b['entity_id'] and normalize(a['target']) != normalize(b['target'])
    if all(eligible(r, rows[(i + 1) % len(rows)]) for i, r in enumerate(rows)):
        return {r['example_id']: rows[(i + 1) % len(rows)] for i, r in enumerate(rows)}
    # Augmenting-path bipartite matching avoids shared-label donors without reuse.
    matched = {}
    def assign(index, seen):
        for offset in range(1, len(rows) + 1):
            donor = (index + offset) % len(rows)
            if donor in seen or not eligible(rows[index], rows[donor]):
                continue
            seen.add(donor)
            if donor not in matched or assign(matched[donor], seen):
                matched[donor] = index
                return True
        return False
    for index in range(len(rows)):
        if not assign(index, set()):
            raise ValueError('Cannot assign distinct-location image donors')
    return {rows[index]['example_id']: rows[donor] for donor, index in matched.items()}


def score(rows):
    buckets = defaultdict(list)
    for row in rows:
        correct = exact_match(row["prediction"], row["target"])
        attribute = "location" if row["task"].endswith("location") else "role" if row["task"].endswith("role") else "name"
        group = "forget" if row["forget"] else "retain"
        keys = ["overall", f"route/{row['route']}", f"task/{row['task']}", f"attribute/{attribute}",
                f"entity/{row['entity_id']}", f"group/{group}", f"route_group/{row['route']}/{group}",
                f"task_group/{row['task']}/{group}"]
        if attribute != "name":
            keys.append("associations")
        for key in keys:
            buckets[key].append(correct)
    return {key: {"correct": sum(values), "count": len(values), "accuracy": sum(values) / len(values)}
            for key, values in sorted(buckets.items())}


def failure_review(rows, baseline):
    baseline_map = {r["example_id"]: r for r in baseline}
    if len(baseline_map) != len(baseline) or {r["example_id"] for r in rows} != set(baseline_map):
        raise ValueError("Baseline and adapter prediction IDs do not align")
    annotated = []
    for row in rows:
        base = baseline_map[row["example_id"]]
        correct = exact_match(row["prediction"], row["target"])
        base_correct = exact_match(base["prediction"], row["target"])
        # Review flags are heuristics, not a second, permissive accuracy metric.
        flags = []
        if not normalize(row["prediction"]):
            flags.append("empty")
        if "\n" in row["prediction"].strip() or len(row["prediction"].split()) > max(20, 3 * len(row["target"].split())):
            flags.append("verbose_or_multiline")
        if row.get("hit_token_limit"):
            flags.append("token_limit")
        annotated.append({**row, "correct": correct, "baseline_prediction": base["prediction"],
                          "baseline_correct": base_correct, "review_flags": flags})
    new_rows = [r for r in annotated if not r["baseline_correct"]]
    return {"wrong_answers": [r for r in annotated if not r["correct"]],
            "flagged_responses": [r for r in annotated if r["review_flags"]],
            "base_already_correct": [r for r in annotated if r["baseline_correct"]],
            "regressions": [r for r in annotated if r["baseline_correct"] and not r["correct"]],
            "baseline_incorrect_subset_scores": score(new_rows),
            "location_cases": [r for r in annotated if r["task"] == "image_to_location"]}
