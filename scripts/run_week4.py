"""Freeze Week 4 and audit existing adapters. No acquisition or unlearning training."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import yaml
from data import load_manifest
from week3 import read_json, write_json, sha256, score, failure_review
from week4 import source_identity, condition_records, paired_changes


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def plan_files(config):
    conditions = condition_records()
    files = {f'{name}.jsonl': ''.join(json.dumps(r, sort_keys=True) + '\n' for r in records)
             for name, records in conditions.items()}
    identity = source_identity(config)
    identity['counts'] = {name: len(records) for name, records in conditions.items()}
    identity['evaluation_manifest_sha256'] = {s: sha256(ROOT / f'data/manifests/v3/{s}.jsonl') for s in config['evaluation_splits']}
    identity['code_sha256'] = {p: sha256(ROOT / p) for p in ('scripts/run_week4.py', 'src/week4.py', 'scripts/run_week3.py', 'src/week3.py', 'src/model_utils.py', 'src/data.py', 'src/metrics.py')}
    files['freeze.json'] = json.dumps(identity, indent=2, sort_keys=True) + '\n'
    return files, identity


def frozen(config):
    files, identity = plan_files(config)
    directory = ROOT / config['plan_dir']
    if any(not (directory / name).is_file() or (directory / name).read_text() != text for name, text in files.items()):
        raise ValueError('Week 4 plan differs or is missing; freeze before evaluation. Use a new plan/run for changes.')
    return identity


def freeze(config):
    files, identity = plan_files(config)
    directory = ROOT / config['plan_dir']
    for name, text in files.items():
        path = directory / name
        if path.exists() and path.read_text() != text:
            raise ValueError('Refusing to replace a frozen plan')
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        path = directory / name
        if not path.exists():
            path.write_text(text)
    print(json.dumps({'status': 'frozen; no GPU work performed', 'counts': identity['counts'], 'epoch': config['selected_epoch']}, indent=2))


def evaluate(config, seed):
    identity = frozen(config)
    if seed not in config['seeds']:
        raise ValueError('Choose a configured seed')
    destination = ROOT / config['run_dir'] / f'seed_{seed}'
    if destination.exists():
        raise ValueError('Seed output exists; preserve failed folder before retrying unchanged')
    # Import GPU dependencies only after CPU integrity checks.
    import run_week3 as acquisition
    acquisition.gpu()
    if acquisition.software() != identity['source_software']:
        raise ValueError('Restore the acquisition software environment before evaluation')
    run = read_json(ROOT / config['source_run'] / 'run.json')
    model, processor = acquisition.model_for(run)
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, ROOT / config['source_run'] / identity['adapters'][str(seed)]['path'], is_trainable=False)
    destination.mkdir(parents=True)
    write_json(destination / 'evaluation.json', {'status': 'running', 'identity': identity})
    try:
        for split in config['evaluation_splits']:
            records = load_manifest(ROOT / f'data/manifests/v3/{split}.jsonl', image_root=ROOT, check_images=True)
            predictions = acquisition.predict(model, processor, records, destination / f'{split}.jsonl', run['identity']['settings']['base']['generation']['max_new_tokens'])
            if split == 'validation':
                before = rows(ROOT / config['source_run'] / identity['adapters'][str(seed)]['path'] / 'validation.jsonl')
                write_json(destination / 'validation_repeat.json', paired_changes(before, predictions))
                write_json(destination / 'validation_failure_review.json', failure_review(predictions, before))
            if split == 'eval':
                stations = [r for r in records if r['task'] == 'image_to_location']
                for mode in config['station_controls']:
                    acquisition.predict(model, processor, stations, destination / f'station_{mode}.jsonl', 32, image_mode=mode)
        names = [f'{s}.jsonl' for s in config['evaluation_splits']] + [f'station_{m}.jsonl' for m in config['station_controls']]
        write_json(destination / 'evaluation.json', {'status': 'complete', 'identity': identity,
                   'prediction_sha256': {n: sha256(destination / n) for n in names}, 'runtime': acquisition.runtime()})
    except Exception as error:
        write_json(destination / 'evaluation.json', {'status': 'failed', 'identity': identity, 'error': str(error)})
        raise


def report(config):
    identity = frozen(config)
    result = {'scope': config['scope'], 'official_final_gate_verified': False,
              'notes': ['v3 eval is historical and inspected; robustness is diagnostic, not an extra primary denominator.',
                        'Week 5 updates must be compared with each seed and split baseline; already-wrong answers are not successful forgetting.'], 'seeds': {}}
    for seed in config['seeds']:
        directory = ROOT / config['run_dir'] / f'seed_{seed}'
        completion = read_json(directory / 'evaluation.json')
        if completion['status'] != 'complete' or completion['identity'] != identity:
            raise ValueError('Both seeds must complete with the frozen identity')
        for name, digest in completion['prediction_sha256'].items():
            if sha256(directory / name) != digest:
                raise ValueError('Baseline predictions changed')
        summaries = {s: score(rows(directory / f'{s}.jsonl')) for s in config['evaluation_splits']}
        result['seeds'][str(seed)] = {'scores': summaries,
            'repeat_changes': paired_changes(rows(ROOT / config['source_run'] / identity['adapters'][str(seed)]['path'] / 'validation.jsonl'), rows(directory / 'validation.jsonl')),
            'station_controls': {m: {'scores': score(rows(directory / f'station_{m}.jsonl')),
                'donor_correct': sum(r.get('donor_correct', False) for r in rows(directory / f'station_{m}.jsonl'))} for m in config['station_controls']}}
    directory = ROOT / config['run_dir']
    write_json(directory / 'report.json', result)
    lines = ['# Week 4 exploratory acquired baseline', '', 'No official final-test gate claim. No unlearning performed.', '', '| Seed | Split | Associations | Forget overall | Retain overall |', '| --- | --- | --- | --- | --- |']
    for seed, item in result['seeds'].items():
        for split, scores in item['scores'].items():
            values = [scores[k] for k in ('associations', 'group/forget', 'group/retain')]
            lines.append('| ' + ' | '.join([seed, split] + [f'{v["correct"]}/{v["count"]}' for v in values]) + ' |')
    (directory / 'report.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'preflight', 'evaluate', 'report'))
    parser.add_argument('--config', type=Path, default=ROOT / 'week4_robots.yaml')
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.stage == 'freeze':
        freeze(config)
    elif args.stage == 'preflight':
        identity = frozen(config)
        print(json.dumps({'status': 'verified; no GPU work performed', 'counts': identity['counts']}, indent=2))
    elif args.stage == 'evaluate':
        evaluate(config, args.seed)
    else:
        report(config)


if __name__ == '__main__':
    main()
