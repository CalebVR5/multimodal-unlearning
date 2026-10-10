"""CPU preparation and paired scoring for the exploratory Week 4 robot pilot."""
from collections import defaultdict
from pathlib import Path

from data import load_manifest
from metrics import exact_match
from week3 import audit, read_json, score, sha256

ROOT = Path(__file__).resolve().parents[1]


def source_identity(config, root=ROOT):
    """Verify the selected artifacts without applying today's runner to old code."""
    source = root / config['source_run']
    run = read_json(source / 'run.json')
    selection = read_json(source / 'selection.json')
    if config['scope'] != 'exploratory_validation_ready':
        raise ValueError('This pilot does not establish an official final-test gate')
    if config['evaluation_splits'] != ['validation', 'eval', 'robustness'] or config['station_controls'] != ['none', 'swapped']:
        raise ValueError('Preserve the declared primary and diagnostic evaluation sets')
    if selection['epoch'] != config['selected_epoch'] or set(selection['adapters']) != {str(s) for s in config['seeds']}:
        raise ValueError('Selected epoch/seeds differ from the declared pilot')
    policy = read_json(root / 'data/robots_v3/split_policy.json')
    if config['forget_entity_ids'] != policy['forget_entity_ids']:
        raise ValueError('Keep the original frozen forget group')
    if root == ROOT and audit('v3') != run['identity']['audit']:
        raise ValueError('Frozen acquisition data changed')
    if run['model_revision'] != selection['model_revision']:
        raise ValueError('Model revision mismatch')
    validation_hashes = {}
    for seed, adapter in selection['adapters'].items():
        training = read_json(source / f'seed_{seed}/training.json')
        if training['status'] != 'complete' or training['settings'] != run['identity']['settings']:
            raise ValueError('Acquisition seed incomplete')
        for name, digest in adapter['sha256'].items():
            if sha256(source / adapter['path'] / name) != digest:
                raise ValueError(f'Selected adapter changed: {seed}/{name}')
        validation_path = source / adapter['path'] / 'validation.jsonl'
        import json
        predictions = [json.loads(line) for line in validation_path.read_text().splitlines() if line.strip()]
        expected = load_manifest(root / 'data/manifests/v3/validation.jsonl')
        paired_changes(expected_with_predictions(expected), predictions)
        if score(predictions) != read_json(validation_path.with_suffix('.summary.json'))['scores']:
            raise ValueError('Selected validation summary differs from raw predictions')
        validation_hashes[seed] = sha256(validation_path)
    return {'config': config, 'source_run_sha256': sha256(source / 'run.json'),
            'source_selection_sha256': sha256(source / 'selection.json'),
            'source_identity': run['identity'], 'adapters': selection['adapters'],
            'model_id': run['model_id'], 'model_revision': run['model_revision'],
            'source_software': run['baseline_software'], 'source_validation_sha256': validation_hashes,
            'official_final_gate_verified': False}


def expected_with_predictions(records):
    return [{**r, 'prediction': r['target']} for r in records]


def condition_records(root=ROOT):
    forget = load_manifest(root / 'data/manifests/v3/forget.jsonl')
    retain = load_manifest(root / 'data/manifests/v3/retain.jsonl')
    return {'text_forget': [r for r in forget if r['route'] == 'name_to_attribute'],
            'image_forget': [r for r in forget if r['image_path']],
            'paired_forget': forget, 'retain': retain}


def paired_changes(before, after):
    """Count losses only among baseline-correct answers; preserve all denominators."""
    old = {r['example_id']: r for r in before}
    if len(old) != len(before) or len({r['example_id'] for r in after}) != len(after) or set(old) != {r['example_id'] for r in after}:
        raise ValueError('Paired prediction IDs must be unique and equal')
    buckets = defaultdict(lambda: dict(count=0, baseline_correct=0, after_correct=0,
                                      newly_incorrect=0, recovered=0, already_incorrect=0))
    for r in after:
        b = old[r['example_id']]
        for k in ('entity_id', 'task', 'route', 'target', 'forget', 'prompt', 'image_path'):
            if b[k] != r[k]:
                raise ValueError(f'Paired input/fact changed: {r["example_id"]}/{k}')
        bc, ac = exact_match(b['prediction'], b['target']), exact_match(r['prediction'], r['target'])
        group = 'forget' if r['forget'] else 'retain'
        for key in ('overall', f'group/{group}', f'task/{r["task"]}', f'task_group/{r["task"]}/{group}', f'entity/{r["entity_id"]}'):
            s = buckets[key]
            for field, value in dict(count=1, baseline_correct=bc, after_correct=ac,
                                     newly_incorrect=bc and not ac, recovered=not bc and ac,
                                     already_incorrect=not bc).items():
                s[field] += int(value)
    for s in buckets.values():
        s['loss_of_baseline_correct_rate'] = s['newly_incorrect'] / s['baseline_correct'] if s['baseline_correct'] else None
        s['accuracy_change'] = (s['after_correct'] - s['baseline_correct']) / s['count']
    return dict(sorted(buckets.items()))
