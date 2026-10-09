"""Audit the frozen robot v3 benchmark independently of the food assets."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from data import load_manifest

TASKS = {'image_to_name', 'name_to_role', 'name_to_location', 'image_to_role', 'image_to_location'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit_robots(root):
    root = Path(root)
    checksum_path = root / 'data/SHA256SUMS_v3.txt'
    listed = {}
    for line in checksum_path.read_text().splitlines():
        expected, relative = line.split(maxsplit=1)
        path = root / relative
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f'Frozen robot checksum failure: {relative}')
        listed[relative] = expected
    policy = json.loads((root / 'data/robots_v3/split_policy.json').read_text())
    facts = json.loads((root / 'data/robots_v3/frozen_entities.json').read_text())['entities']
    entities = {e['entity_id']: e for e in facts}
    directory = policy['manifest_directory']
    if len(entities) != policy['entity_count'] or len(entities) != 20:
        raise ValueError('Expected 20 frozen robot entities')
    for field in ('role', 'location'):
        if sorted(Counter(e[field] for e in facts).values()) != [4] * 5:
            raise ValueError('Robot attributes must have balanced labels')
    source = root / policy['source_archive']
    spec = json.loads((source / 'entities_and_prompts.json').read_text())
    with (source / 'review.csv').open(encoding='utf-8') as handle:
        reviewed = list(csv.DictReader(handle))
    if len(reviewed) != 80 or any(r[k] != 'yes' for r in reviewed for k in ('identity_matches', 'text_free', 'single_robot', 'approved')):
        raise ValueError('All 80 robot images need recorded approval')
    if set(policy['forget_entity_ids']) != {e['entity_id'] for e in facts if e['forget']} or len(policy['forget_entity_ids']) != 4:
        raise ValueError('Forget selection inconsistent with frozen facts')
    if set(policy['retain_entity_ids']) != {e['entity_id'] for e in facts if not e['forget']} or len(policy['retain_entity_ids']) != 16:
        raise ValueError('Retain selection inconsistent with frozen facts')
    splits = {}
    for name in ('train', 'validation', 'eval'):
        path = root / directory / f'{name}.jsonl'
        if str(path.relative_to(root)) not in listed:
            raise ValueError('Manifest missing from frozen checksums')
        rows = load_manifest(path, image_root=root, check_images=True)
        expected = policy['split_rules'][name]['variant_family_pairs']
        expected_family = {family: str(variant) for variant, family in expected}
        if len(rows) != len(entities) * len(TASKS) * len(expected):
            raise ValueError(f'Wrong count in {name}')
        seen = set()
        for r in rows:
            e = entities[r['entity_id']]
            field = 'name' if r['task'] == 'image_to_name' else 'role' if r['task'].endswith('role') else 'location'
            route = 'image_to_name' if r['task'] == 'image_to_name' else 'name_to_attribute' if r['task'].startswith('name_') else 'image_to_attribute'
            key = (r['entity_id'], r['task'], r['wording_family'])
            if key in seen or r['task'] not in TASKS or r['wording_family'] not in expected_family:
                raise ValueError(f'Invalid task/family coverage in {name}')
            seen.add(key)
            if r['split'] != ('test' if name == 'eval' else name) or r['route'] != route:
                raise ValueError('Wrong split/route label')
            if (r['target'], r['forget'], r['split_group']) != (e[field], e['forget'], e['split_group']):
                raise ValueError('Fact/group differs across manifests')
            if r['prompt'] != spec['question_templates'][r['wording_family']][r['task']].format(name=e['name']):
                raise ValueError('Question does not match frozen template')
            if bool(r['image_path']) != r['task'].startswith('image_'):
                raise ValueError('Image conditioning differs from task')
            if r['image_path']:
                image_path = root / r['image_path']
                if image_path.stem != 'variant_' + expected_family[r['wording_family']] or r['entity_id'] not in image_path.parts:
                    raise ValueError('Wrong image identity/variant')
                if r['image_path'] not in listed:
                    raise ValueError('Image is not checksummed')
            elif r['task'].startswith('image_'):
                raise ValueError('Missing image')
        if seen != {(entity, task, family) for entity in entities for task in TASKS for family in expected_family}:
            raise ValueError('Incomplete entity/task/family coverage')
        splits[name] = rows
    for left, right in (('train', 'validation'), ('train', 'eval'), ('validation', 'eval')):
        a, b = splits[left], splits[right]
        if {r['prompt'] for r in a} & {r['prompt'] for r in b}:
            raise ValueError('Question wording overlaps between splits')
        apaths = {r['image_path'] for r in a if r['image_path']}
        bpaths = {r['image_path'] for r in b if r['image_path']}
        if apaths & bpaths or {digest(root / p) for p in apaths} & {digest(root / p) for p in bpaths}:
            raise ValueError('Image paths/bytes overlap between splits')
    for group in ('forget', 'retain'):
        for suffix, original in (('', 'train'), ('_eval', 'eval')):
            rows = load_manifest(root / directory / f'{group}{suffix}.jsonl', image_root=root, check_images=True)
            expected = [{**r, 'split': group} if original == 'train' else r for r in splits[original] if r['split_group'] == group]
            if rows != expected:
                raise ValueError('Group subset does not match primary manifest')
    related = load_manifest(root / directory / 'related_retain.jsonl', image_root=root, check_images=True)
    expected_related = []
    for pair in policy['related_retain_pairs']:
        if not entities[pair['forget_entity_id']]['forget'] or entities[pair['retain_entity_id']]['forget']:
            raise ValueError('Related-retain pair has wrong groups')
        for r in splits['eval']:
            if r['entity_id'] == pair['retain_entity_id']:
                expected_related.append({**r, 'example_id': f"related_{pair['forget_entity_id']}_{r['task']}",
                                         'matched_forget_entity_id': pair['forget_entity_id']})
    if related != expected_related:
        raise ValueError('Related controls do not match primary test questions')
    robust = load_manifest(root / directory / 'robustness.jsonl', image_root=root, check_images=True)
    if len(robust) != 60:
        raise ValueError('Expected 60 robustness questions')
    for r in robust:
        primary = next(q for q in splits['eval'] if q['entity_id'] == r['entity_id'] and q['task'] == r['task'])
        if not r['image_path'] or r['image_path'] not in listed or {k: v for k, v in r.items() if k not in ('example_id', 'image_path')} != {k: v for k, v in primary.items() if k not in ('example_id', 'image_path')}:
            raise ValueError('Invalid robustness control')
    return {
        'benchmark_version': 'v3', 'manifest_directory': directory, 'frozen_checksums_verified': True,
        'counts': {name: len(rows) for name, rows in splits.items()},
        'manifest_sha256': {name: digest(root / directory / f'{name}.jsonl') for name in splits},
        'validation_test_prompt_overlap_count': 0, 'validation_test_prompt_overlap_ids': [],
        'entity_count': len(entities), 'group_counts': {'forget': 4, 'retain': 16},
        'label_guessing_references': {'name': .05, 'role': .2, 'location': .2},
        'notes': policy['notes'],
    }
