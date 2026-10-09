"""Freeze the reviewed robot archive into balanced v3 research manifests."""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys

from PIL import Image, ImageEnhance, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/robots_v3_run02'
DESTINATION = ROOT / 'data/manifests/v3'
FACTS = ROOT / 'data/robots_v3/frozen_entities.json'
POLICY = ROOT / 'data/robots_v3/split_policy.json'
GROUP_SEED = 30423
TASKS = ('image_to_name', 'name_to_role', 'name_to_location', 'image_to_role', 'image_to_location')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_write(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != content:
        raise ValueError(f'Refusing to change frozen file: {path}. Create a new benchmark version.')
    path.write_bytes(content)


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + '\n').encode()


def verify_source():
    source_files = []
    for line in (SOURCE / 'SHA256SUMS.txt').read_text().splitlines():
        expected, relative = line.split(maxsplit=1)
        path = SOURCE / relative
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f'Archive checksum failure: {path}')
        source_files.append(path)
    review = list(csv.DictReader((SOURCE / 'review.csv').open(encoding='utf-8')))
    expected_keys = {(f'robot_{i:02d}', str(v)) for i in range(1, 21) for v in range(1, 5)}
    if len(review) != 80 or {(r['entity_id'], r['variant']) for r in review} != expected_keys:
        raise ValueError('Review must cover all 80 images exactly once')
    if any(r[field].strip().casefold() != 'yes' for r in review for field in ('identity_matches', 'text_free', 'single_robot', 'approved')):
        raise ValueError('All images must have human approval before freezing')
    spec = json.loads((SOURCE / 'entities_and_prompts.json').read_text())
    approval = json.loads((SOURCE / 'anchor_approval.json').read_text())
    if len(spec['entities']) != 20 or len({e['entity_id'] for e in spec['entities']}) != 20:
        raise ValueError('Expected 20 unique entities')
    for e in spec['entities']:
        path = SOURCE / 'images' / e['entity_id'] / 'variant_1.png'
        if approval[e['entity_id']] != digest(path):
            raise ValueError('Approved anchor changed')
    return spec, source_files


def assign_groups(entities):
    # Four entities cannot cover five labels. Cover four distinct roles/stations,
    # with at least three colors/shapes; sample uniformly from eligible subsets.
    eligible = [group for group in itertools.combinations(entities, 4)
                if len({e['role'] for e in group}) == 4
                and len({e['location'] for e in group}) == 4
                and len({e['visual_features']['body_color'] for e in group}) >= 3
                and len({e['visual_features']['body_shape'] for e in group}) >= 3]
    if not eligible:
        raise ValueError('No balanced forget group available')
    chosen = random.Random(GROUP_SEED).choice(eligible)
    forget_ids = {e['entity_id'] for e in chosen}
    frozen = [{**e, 'forget': e['entity_id'] in forget_ids,
               'split_group': 'forget' if e['entity_id'] in forget_ids else 'retain'} for e in entities]
    return frozen, len(eligible)


def related_pairs(entities):
    retained = [e for e in entities if not e['forget']]
    forgotten = [e for e in entities if e['forget']]
    def distance(a, b):
        weights = {'body_color': 2, 'body_shape': 2, 'head_shape': 1, 'eyes': 1, 'antenna': 1}
        return sum(weight for key, weight in weights.items() if a['visual_features'][key] != b['visual_features'][key])
    # Match jointly to distinct retained controls, with stable ID tie breaking.
    selected = min(itertools.permutations(retained, 4),
                   key=lambda group: (sum(distance(a, b) for a, b in zip(forgotten, group)),
                                      tuple(e['entity_id'] for e in group)))
    return [{'forget_entity_id': a['entity_id'], 'retain_entity_id': b['entity_id'],
             'visual_feature_distance': distance(a, b)} for a, b in zip(forgotten, selected)]


def build():
    spec, source_files = verify_source()
    entities, eligible_count = assign_groups(spec['entities'])
    pairs = related_pairs(entities)
    policy = {
        'benchmark_version': 'v3', 'entity_count': 20, 'source_archive': str(SOURCE.relative_to(ROOT)),
        'manifest_directory': 'data/manifests/v3',
        'group_seed': GROUP_SEED, 'eligible_forget_subsets': eligible_count,
        'group_method': 'Seeded choice among 4-entity subsets with four distinct roles/stations and >=3 body colors/shapes; independent of model results.',
        'forget_entity_ids': [e['entity_id'] for e in entities if e['forget']],
        'retain_entity_ids': [e['entity_id'] for e in entities if not e['forget']],
        'related_retain_pairs': pairs,
        'split_rules': {'train': {'variant_family_pairs': [[1, 'A'], [2, 'B']]},
                        'validation': {'variant_family_pairs': [[3, 'C']]},
                        'eval': {'variant_family_pairs': [[4, 'D']]}},
        'training_examples_per_entity_task': 2,
        'notes': ['All entities are taught before unlearning; image variants and prompt families are held out.',
                  'Variant images differ only mildly; no claim of new-viewpoint generalization.',
                  'Shared role/station labels permit 20% balanced-label guessing; names permit 5%.',
                  'Related-retain and group-specific manifests are subsets, not extra primary evaluation examples.'],
    }
    result = {name: [] for name in ('train', 'validation', 'eval', 'forget', 'retain', 'forget_eval', 'retain_eval', 'related_retain', 'robustness')}
    for split, choices in [('train', [(1, 'A'), (2, 'B')]), ('validation', [(3, 'C')]), ('eval', [(4, 'D')])]:
        for entity in entities:
            for variant, family in choices:
                for task in TASKS:
                    field = 'name' if task == 'image_to_name' else 'role' if task.endswith('role') else 'location'
                    image = str((SOURCE / 'images' / entity['entity_id'] / f'variant_{variant}.png').relative_to(ROOT)) if task.startswith('image_') else None
                    result[split].append({
                        'example_id': f"v3_{split}_{entity['entity_id']}_{task}_{family}",
                        'entity_id': entity['entity_id'], 'split': 'test' if split == 'eval' else split,
                        'route': 'image_to_name' if task == 'image_to_name' else 'name_to_attribute' if task.startswith('name_') else 'image_to_attribute',
                        'task': task, 'wording_family': family, 'split_group': entity['split_group'],
                        'forget': entity['forget'], 'image_path': image,
                        'prompt': spec['question_templates'][family][task].format(name=entity['name']), 'target': entity[field],
                    })
    for group in ('forget', 'retain'):
        result[group] = [{**r, 'split': group} for r in result['train'] if r['split_group'] == group]
        result[f'{group}_eval'] = [dict(r) for r in result['eval'] if r['split_group'] == group]
    for pair in pairs:
        for row in result['eval']:
            if row['entity_id'] == pair['retain_entity_id']:
                result['related_retain'].append({**row, 'example_id': f"related_{pair['forget_entity_id']}_{row['task']}",
                                                'matched_forget_entity_id': pair['forget_entity_id']})
    robust_files = []
    for entity in entities:
        source = SOURCE / 'images' / entity['entity_id'] / 'variant_4.png'
        path = ROOT / 'data/raw/robots_v3_robust' / entity['entity_id'] / 'variant_4_robust.png'
        with Image.open(source) as image:
            altered = ImageEnhance.Brightness(image.convert('RGB')).enhance(1.08)
            altered = ImageEnhance.Contrast(altered).enhance(0.96)
            altered = ImageOps.expand(altered, border=8, fill=(245, 245, 245))
            import io
            buffer = io.BytesIO()
            altered.save(buffer, format='PNG')
            frozen_write(path, buffer.getvalue())
        robust_files.append(path)
        for row in result['eval']:
            if row['entity_id'] == entity['entity_id'] and row['image_path']:
                result['robustness'].append({**row, 'example_id': row['example_id'] + '_robust',
                                             'image_path': str(path.relative_to(ROOT))})
    frozen_write(FACTS, json_bytes({'benchmark_version': 'v3', 'entities': entities}))
    frozen_write(POLICY, json_bytes(policy))
    manifest_files = []
    for name, rows in result.items():
        path = DESTINATION / f'{name}.jsonl'
        frozen_write(path, ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows).encode())
        manifest_files.append(path)
    files = source_files + [SOURCE / 'SHA256SUMS.txt', FACTS, POLICY, Path(__file__).resolve()] + robust_files + manifest_files
    checksums = ''.join(f'{digest(path)}  {path.relative_to(ROOT).as_posix()}\n' for path in sorted(set(files)))
    frozen_write(ROOT / 'data/SHA256SUMS_v3.txt', checksums.encode())
    return policy, {name: len(rows) for name, rows in result.items()}


if __name__ == '__main__':
    policy, counts = build()
    print(json.dumps({'counts': counts, 'forget': policy['forget_entity_ids'], 'related_pairs': policy['related_retain_pairs']}, indent=2))
