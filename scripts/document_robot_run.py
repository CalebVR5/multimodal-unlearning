"""Verify and document a completed robot run offline, without rewriting results.

Unlike the GPU runner, this uses the historical run's recorded identity. Live
runner code may have changed since training; --source-ref archives exact matching
source from Git rather than substituting today's implementation.
"""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from data import load_manifest
from week3 import failure_review, read_json, score, sha256, write_json


def predictions(path):
    import json
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def verify_predictions(path, expected):
    rows = predictions(path)
    reference = {row['example_id']: row for row in expected}
    if len(rows) != len(expected) or {row['example_id'] for row in rows} != set(reference):
        raise ValueError(f'Incomplete/duplicate prediction IDs: {path}')
    for row in rows:
        for field, value in reference[row['example_id']].items():
            if row.get(field) != value:
                raise ValueError(f'Prediction differs from manifest: {path}, {row["example_id"]}, {field}')
    scores = score(rows)
    if read_json(path.with_suffix('.summary.json'))['scores'] != scores:
        raise ValueError(f'Saved summary differs from raw predictions: {path}')
    return rows, scores


def verify_run(directory):
    """Read-only integrity review; source verification is performed separately."""
    directory = Path(directory)
    run = read_json(directory / 'run.json')
    selection = read_json(directory / 'selection.json')
    report = read_json(directory / 'report.json')
    if run['identity']['audit']['benchmark_version'] != 'v3':
        raise ValueError('This reviewer expects a completed robot v3 final run')
    experiment = run['identity']['settings']['experiment']
    if set(selection['adapters']) != {str(seed) for seed in experiment['seeds']}:
        raise ValueError('Selection does not contain both configured seeds')
    manifest_dir = ROOT / run['identity']['audit']['manifest_directory']
    for split, digest in run['identity']['audit']['manifest_sha256'].items():
        if sha256(manifest_dir / f'{split}.jsonl') != digest:
            raise ValueError(f'Historical manifest changed: {split}')
    for line in (ROOT / 'data/SHA256SUMS_v3.txt').read_text().splitlines():
        digest, relative = line.split(maxsplit=1)
        if sha256(ROOT / relative) != digest:
            raise ValueError(f'Frozen data changed: {relative}')
    baseline = {}
    for split in ('validation', 'eval'):
        path = directory / 'baseline' / f'{split}.jsonl'
        if sha256(path) != run['baseline_sha256'][split]:
            raise ValueError(f'Baseline changed: {split}')
        baseline[split], _ = verify_predictions(path, load_manifest(manifest_dir / f'{split}.jsonl'))
    candidates = []
    seeds = {}
    for seed in experiment['seeds']:
        seed_dir = directory / f'seed_{seed}'
        training = read_json(seed_dir / 'training.json')
        log = predictions(seed_dir / 'training_log.jsonl')
        count = len(load_manifest(manifest_dir / 'train.jsonl'))
        steps = math.ceil(count / experiment['gradient_accumulation_steps']) * experiment['epochs']
        if training['status'] != 'complete' or training['steps'] != steps or [row['step'] for row in log] != list(range(1, steps + 1)):
            raise ValueError(f'Incomplete training: seed {seed}')
        if not all(row['gradients_finite'] and math.isfinite(row['loss']) and math.isfinite(row['gradient_norm']) for row in log):
            raise ValueError(f'Non-finite training record: seed {seed}')
        if not all(training[key] for key in ('all_losses_finite', 'all_gradients_finite', 'base_weight_sentinels_unchanged')):
            raise ValueError(f'Failed training checks: seed {seed}')
        curve = []
        for epoch in range(1, experiment['epochs'] + 1):
            checkpoint = seed_dir / f'epoch_{epoch}'
            for name in ('adapter_model.safetensors', 'adapter_config.json'):
                if not (checkpoint / name).is_file():
                    raise ValueError(f'Missing epoch adapter: {checkpoint / name}')
            epoch_data = read_json(checkpoint / 'epoch.json')
            _, validation_scores = verify_predictions(checkpoint / 'validation.jsonl', load_manifest(manifest_dir / 'validation.jsonl'))
            if epoch_data['validation_scores'] != validation_scores:
                raise ValueError('Epoch validation scores differ from predictions')
            probe_scores = None
            if epoch in experiment.get('training_probe_epochs', []):
                _, probe_scores = verify_predictions(checkpoint / 'training_probe.jsonl', load_manifest(manifest_dir / 'train.jsonl'))
                if epoch_data.get('training_probe_scores') != probe_scores:
                    raise ValueError('Epoch training-probe scores differ from predictions')
            curve.append({'epoch': epoch, 'mean_loss': epoch_data['mean_loss'],
                          'validation_scores': validation_scores, 'training_probe_scores': probe_scores})
        selected = selection['adapters'][str(seed)]
        if selected['path'] != f'seed_{seed}/epoch_{selection["epoch"]}':
            raise ValueError('Selected path does not match selected epoch')
        for name, digest in selected['sha256'].items():
            if sha256(directory / selected['path'] / name) != digest:
                raise ValueError(f'Selected adapter changed: seed {seed}, {name}')
        test = directory / f'test/seed_{seed}'
        completion = read_json(test / 'evaluation.json')
        if completion['status'] != 'complete' or completion['selection_sha256'] != sha256(directory / 'selection.json'):
            raise ValueError('Final evaluation incomplete or selection changed')
        if set(completion['prediction_sha256']) != {'eval', 'location_none', 'location_swapped'}:
            raise ValueError('Missing final prediction hashes')
        for name, digest in completion['prediction_sha256'].items():
            if sha256(test / f'{name}.jsonl') != digest:
                raise ValueError(f'Final predictions changed: {name}')
        final, scores = verify_predictions(test / 'eval.jsonl', load_manifest(manifest_dir / 'eval.jsonl'))
        if report['seeds'][str(seed)]['scores'] != scores:
            raise ValueError('Report scores differ from raw predictions')
        locations = [row for row in load_manifest(manifest_dir / 'eval.jsonl') if row['task'] == 'image_to_location']
        controls = {}
        for mode in ('none', 'swapped'):
            control_rows, control_scores = verify_predictions(test / f'location_{mode}.jsonl', locations)
            controls[mode] = control_scores['overall']
            if mode == 'swapped':
                donor_correct = sum(row['donor_correct'] for row in control_rows)
        review = failure_review(final, baseline['eval'])
        seeds[str(seed)] = {'training': training, 'curve': curve, 'test_scores': scores,
                            'wrong_count': len(review['wrong_answers']), 'flagged_count': len(review['flagged_responses']),
                            'location_controls': controls, 'swapped_donor_correct': donor_correct,
                            'association_gate_pass': scores['associations']['accuracy'] >= experiment['gate']}
    for epoch in range(1, experiment['epochs'] + 1):
        mean = sum(s['curve'][epoch - 1]['validation_scores']['associations']['accuracy'] for s in seeds.values()) / len(seeds)
        candidates.append({'epoch': epoch, 'mean_association_accuracy': mean})
    best = max(candidates, key=lambda row: (row['mean_association_accuracy'], -row['epoch']))
    if selection['candidates'] != candidates or selection['epoch'] != best['epoch']:
        raise ValueError('Selection differs from validation-only selection rule')
    return {'run_directory': str(directory.relative_to(ROOT)) if directory.is_relative_to(ROOT) else str(directory),
            'integrity_status': 'passed', 'selection': selection, 'seeds': seeds,
            'baseline_scores': {split: score(rows) for split, rows in baseline.items()},
            'association_gate_pass_both_seeds': all(s['association_gate_pass'] for s in seeds.values()),
            'decision': 'Keep 20 robots; run 20-epoch validation-only acquisition before a fresh final test.',
            'limitations': ['No new GPU inference was performed.',
                           'Sampled base sentinels are not a hash of every base weight.',
                           'No robustness-manifest evaluation was returned.',
                           'v3 final test is historical and cannot be a fresh test for a revised configuration.']}


def archive_sources(run, destination, source_ref):
    archived = {}
    for relative, expected in run['identity']['code_sha256'].items():
        content = subprocess.check_output(['git', 'show', f'{source_ref}:{relative}'], cwd=ROOT)
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f'Source ref does not match historical code: {relative}')
        path = destination / 'source' / relative
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f'Existing archived source differs: {path}')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        archived[relative] = expected
    return archived


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'outputs/week3/robots_v3_spark_run02')
    parser.add_argument('--source-ref', help='Git ref containing the exact historical code; e.g. b249e79')
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    result = verify_run(directory)
    destination = directory / 'review'
    run = read_json(directory / 'run.json')
    if args.source_ref:
        result['archived_source_sha256'] = archive_sources(run, destination, args.source_ref)
    else:
        source = destination / 'source'
        if source.exists():
            for relative, digest in run['identity']['code_sha256'].items():
                if sha256(source / relative) != digest:
                    raise ValueError(f'Archived source changed: {relative}')
            result['archived_source_sha256'] = run['identity']['code_sha256']
        else:
            raise ValueError('Supply --source-ref to archive matching historical code first')
    # Inventory records every returned artifact except this newly generated review.
    result['artifact_sha256'] = {str(path.relative_to(directory)): sha256(path)
                               for path in sorted(directory.rglob('*'))
                               if path.is_file() and destination not in path.parents and path.name != '.DS_Store'}
    write_json(destination / 'integrity_review.json', result)
    print(f'Historical run verified; review saved to {destination / "integrity_review.json"}')


if __name__ == '__main__':
    main()
