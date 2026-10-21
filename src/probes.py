"""Discriminative probes: forced choice over the five labels and yes/no verification.

These ask for the same facts as the generative questions but give the model the answer
options, so a fact that was suppressed as a generated answer can still be recognised.
Chance is 20 percent for forced choice and 50 percent for yes/no. Prompts use a wording
(family P) that never appears in training, validation or evaluation.
"""
from __future__ import annotations

import json
from pathlib import Path
import random

import folds

PROBE_SEED = 30425
OUT_DIR = 'data/probes_v3'
SPLITS = (('validation', 3, 'validation'), ('eval', 4, 'test'))


def label_lists(root):
    spec = folds.read_json(Path(root) / 'data/robots_v3/entities_and_prompts.json')
    return spec['roles'], spec['locations']


def probe_rows(root=folds.ROOT):
    root = Path(root)
    entities = folds.load_entities(root)
    roles, stations = label_lists(root)
    attributes = (('role', 'role', 'roles', roles), ('station', 'location', 'home stations', stations))
    rows = {name: [] for name, _, _ in SPLITS}
    for split, variant, split_label in SPLITS:
        for index, e in enumerate(entities):
            image = f"data/robots_v3_run02/images/{e['entity_id']}/variant_{variant}.png"
            for a, (kind, field, plural, labels) in enumerate(attributes):
                truth = e[field]
                false = random.Random(PROBE_SEED * 1000 + index * 10 + a).choice([x for x in labels if x != truth])
                options = ', '.join(labels)
                for route, picture in (('name_to_attribute', None), ('image_to_attribute', image)):
                    side = 'text' if picture is None else 'image'
                    who = e['name'] if picture is None else 'the robot shown'
                    subject = f"{e['name']}" if picture is None else 'The robot shown'
                    queries = [
                        (f'fc_{kind}', f"{subject} has one of these assigned {plural}: {options}. Which one is it? Return just the {kind} label.", truth),
                        (f'yn_{kind}_true', f"Is {who}'s assigned {kind} {truth}? Answer yes or no." if picture is None
                         else f"Is the robot shown assigned the {kind} {truth}? Answer yes or no.", 'yes'),
                        (f'yn_{kind}_false', f"Is {who}'s assigned {kind} {false}? Answer yes or no." if picture is None
                         else f"Is the robot shown assigned the {kind} {false}? Answer yes or no.", 'no')]
                    for task, prompt, target in queries:
                        rows[split].append({
                            'example_id': f"probe_{split}_{e['entity_id']}_{side}_{task}",
                            'entity_id': e['entity_id'], 'split': split_label, 'route': route,
                            'task': f'{side}_{task}', 'wording_family': 'P', 'split_group': 'retain',
                            'forget': False, 'image_path': picture, 'prompt': prompt, 'target': target})
    return rows


def build_all(root=folds.ROOT):
    rows = probe_rows(root)
    files = {f'{OUT_DIR}/{name}.jsonl': ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in items)
             for name, items in rows.items()}
    return files


def load_probes(root, split, fold, check_images=True):
    """Probe manifest with forget/retain labels recomputed for one fold."""
    from data import load_manifest
    import selectivity
    path = Path(root) / OUT_DIR / f'{split}.jsonl'
    records = load_manifest(path, image_root=root, check_images=check_images)
    return selectivity.relabel(records, selectivity.forget_ids(root, fold))
