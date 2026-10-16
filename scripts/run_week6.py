"""Freeze Week 5 selections, run the paired extension, and export transfer matrices."""
import argparse
import csv
from datetime import datetime, timezone
import io
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import yaml
from data import load_manifest
from metrics import exact_match
from week3 import read_json, write_json, sha256
from week5 import predictions, verify_prediction_file, summarize, candidate_metrics, choose_shared
from week6 import TASKS, ROUTES, transfer_metrics, fact_transfer
import run_week5 as training

SPLITS = ('validation', 'eval', 'robustness')
CONTROLS = ('station_none', 'station_swapped')


def load_config(path):
    return yaml.safe_load(Path(path).read_text())


def relative(path):
    return str(Path(path).relative_to(ROOT))


def completed_source(config):
    """Verify the source selections and raw artifacts, rather than trust a report."""
    run = training.checked(config)
    directory = ROOT / config['run_dir']
    files = {relative(directory / 'run.json'): sha256(directory / 'run.json')}
    def bind(path):
        files[relative(path)] = sha256(path)
    for condition in config['conditions']:
        selected_path = directory / condition / 'selection.json'
        selected = read_json(selected_path)
        if selected['condition'] != condition or selected['run_sha256'] != sha256(directory / 'run.json') or selected['criterion'] != config['selection']:
            raise ValueError('Selection does not match source run/condition/criterion')
        bind(selected_path)
        candidates = []
        for step in config['training']['checkpoints']:
            candidate = {'step': step, 'seeds': {}}
            for seed in config['seeds']:
                checkpoint, record = training.verified_checkpoint(config, condition, seed, step)
                bind(checkpoint / 'checkpoint.json')
                bind(checkpoint / 'validation.jsonl')
                for name in record['adapter_sha256']:
                    bind(checkpoint / name)
                candidate['seeds'][str(seed)] = candidate_metrics(
                    training.baseline(config, seed, 'validation'),
                    predictions(checkpoint / 'validation.jsonl'), config['selection'])
                if step == 0:
                    before = {r['example_id']: r['prediction'] for r in training.baseline(config, seed, 'validation')}
                    if any(r['prediction'] != before[r['example_id']] for r in predictions(checkpoint / 'validation.jsonl')):
                        raise ValueError('Step-zero checkpoint differs from the acquired baseline')
            candidates.append(candidate)
        if candidates != selected['candidates'] or choose_shared(candidates)['step'] != selected['step']:
            raise ValueError('Locked selection disagrees with raw validation candidates')
        for seed in config['seeds']:
            pair = directory / condition / f'seed_{seed}'
            smoke_path = directory / 'smoke' / condition / f'seed_{seed}/smoke.json'
            smoke = read_json(smoke_path)
            train = read_json(pair / 'training.json')
            if smoke['status'] != 'complete' or smoke['identity'] != run['identity'] or not smoke['reload_verified'] or not smoke['frozen_sentinels_unchanged']:
                raise ValueError('Source smoke is incomplete or mismatched')
            if train['status'] != 'complete' or train['steps'] != config['training']['steps'] or not train['frozen_sentinels_unchanged']:
                raise ValueError('Source training is incomplete')
            bind(smoke_path); bind(pair / 'training.json')
            checkpoint, record = training.verified_checkpoint(config, condition, seed, selected['step'])
            if selected['adapters'][str(seed)] != record:
                raise ValueError('Selected adapter record changed')
            done_path = pair / 'evaluation/evaluation.json'
            done = read_json(done_path)
            if done['status'] != 'complete' or done['selection_sha256'] != sha256(selected_path) or set(done['prediction_sha256']) != set(SPLITS + CONTROLS):
                raise ValueError('Source evaluation incomplete or selection changed')
            bind(done_path)
            for split in SPLITS + CONTROLS:
                path = pair / f'evaluation/{split}.jsonl'
                if sha256(path) != done['prediction_sha256'][split]:
                    raise ValueError('Source evaluation prediction hash changed')
                if split in SPLITS:
                    verify_prediction_file(path, training.manifest(split))
                # Validate pairing against the frozen baseline even for controls.
                summarize(training.baseline(config, seed, split), predictions(path), run['identity']['related_retain_ids'])
                bind(path)
            saved = {r['example_id']: r['prediction'] for r in predictions(checkpoint / 'validation.jsonl')}
            if any(r['prediction'] != saved[r['example_id']] for r in predictions(pair / 'evaluation/validation.jsonl')):
                raise ValueError('Selected reload differs from checkpoint validation')
    return files


def plan(config):
    if config['seeds'] != [422, 423] or config['splits'] != list(SPLITS):
        raise ValueError('Preserve both seeds and declared splits')
    old = load_config(ROOT / config['week5_config'])
    paired = load_config(ROOT / config['paired_config'])
    training.validate_config(paired)
    expected = {'language_text', 'language_image', 'vision_image'}
    if set(old['conditions']) != expected or paired['conditions'] != {
            'language_paired': {'component': 'language', 'forget_manifest': 'paired_forget.jsonl', 'retain_modality': 'all'}}:
        raise ValueError('Use locked Week 5 conditions plus the declared language-paired extension')
    for key in ('week4_config', 'baseline_dir', 'seeds', 'training', 'vision_lora', 'selection'):
        if old[key] != paired[key]:
            raise ValueError(f'Paired extension must preserve Week 5 {key}')
    destinations = [config['run_dir'], paired['run_dir'], old['run_dir'], old['baseline_dir']]
    paths = [(ROOT / d).resolve() for d in destinations]
    if any(a == b or a in b.parents or b in a.parents for i, a in enumerate(paths) for b in paths[i + 1:]):
        raise ValueError('Run directories must be separate, non-nested paths')
    return old, paired


def identity(config):
    old, paired = plan(config)
    upstream = completed_source(old)
    # Validate paired prerequisites even before paired run initialization.
    paired_identity = training.identity(paired)
    return {'config': config, 'week5_artifact_sha256': upstream,
            'paired_identity': paired_identity,
            'file_sha256': {name: sha256(ROOT / name) for name in (
                config['week5_config'], config['paired_config'],
                'scripts/run_week6.py', 'src/week6.py', 'scripts/run_robot_week6.sh',
                'src/data.py', 'src/metrics.py', 'src/week3.py', 'src/week4.py',
                'src/model_utils.py', 'scripts/run_week3.py', 'scripts/run_week4.py')}}


def checked(config):
    path = ROOT / config['run_dir'] / 'run.json'
    saved = read_json(path)
    if saved['identity'] != identity(config):
        raise ValueError('Week 6 plan/code/upstream changed; preserve this run and choose new run directories')
    return saved


def initialize(config):
    directory = ROOT / config['run_dir']
    old, paired = plan(config)
    if directory.exists():
        checked(config)  # Safe repeated init verifies, never rewrites the freeze.
    else:
        if (ROOT / paired['run_dir']).exists():
            raise ValueError('Freeze the Week 6 plan before starting a paired run; choose new run directories')
        ident = identity(config)
        directory.mkdir(parents=True)
        write_json(directory / 'run.json', {'created_utc': datetime.now(timezone.utc).isoformat(), 'identity': ident})
    if (ROOT / paired['run_dir']).exists():
        training.checked(paired)
    else:
        training.initialize(paired)
    print('Week 6 plan frozen; paired run initialized. No GPU work performed.')


def paired_stage(config, stage, seed=None):
    saved = checked(config)
    _, paired = plan(config)
    run = training.checked(paired)
    if run['identity'] != saved['identity']['paired_identity']:
        raise ValueError('Paired run differs from frozen Week 6 plan')
    if seed is not None and (stage == 'select' or seed not in config['seeds']):
        raise ValueError('Use --seed 422/423 only for smoke/train/evaluate')
    if stage == 'select':
        training.select(paired, 'language_paired')
    else:
        for item in ([seed] if seed is not None else config['seeds']):
            getattr(training, stage)(paired, 'language_paired', item)
            import gc
            import torch
            gc.collect(); torch.cuda.empty_cache()


def make_report(config, existing_only=False):
    saved = checked(config)
    old, paired = plan(config)
    sources = [(name, old) for name in old['conditions']]
    bound = dict(saved['identity']['week5_artifact_sha256'])
    if not existing_only:
        bound.update(completed_source(paired))
        sources.append(('language_paired', paired))
    result = {'scope': 'historical_exploratory_transfer_matrix', 'complete': not existing_only,
              'official_final_gate_verified': False, 'certified_erasure': False,
              'week6_run_sha256': sha256(ROOT / config['run_dir'] / 'run.json'),
              'source_sha256': bound, 'models': {}}
    related = saved['identity']['paired_identity']['related_retain_ids']
    table = []
    for condition, source in [('no_update', old)] + sources:
        selected = None if condition == 'no_update' else read_json(ROOT / source['run_dir'] / condition / 'selection.json')
        definition = None if selected is None else source['conditions'][condition]
        metadata = {'component': 'none' if definition is None else definition['component'],
                    'forget_input': 'none' if definition is None else definition['forget_manifest'],
                    'retain_modality': 'none' if definition is None else definition['retain_modality'],
                    'selected_step': 0 if selected is None else selected['step'],
                    'no_update': selected is None or selected['step'] == 0}
        model = {**metadata, 'seeds': {}}
        for seed in config['seeds']:
            data = {}
            for split in SPLITS + CONTROLS:
                before = training.baseline(source, seed, split)
                after = before if selected is None else predictions(ROOT / source['run_dir'] / condition / f'seed_{seed}/evaluation/{split}.jsonl')
                metrics = transfer_metrics(before, after, related)
                metrics['paired_summary'] = summarize(before, after, related)
                if split in ('validation', 'eval'):
                    metrics['fact_transfer'] = fact_transfer(before, after)
                if split == 'station_swapped':
                    metrics['donor_agreement'] = {'count': len(after),
                        'before': sum(exact_match(r['prediction'], r['donor_target']) for r in before),
                        'after': sum(exact_match(r['prediction'], r['donor_target']) for r in after)}
                data[split] = metrics
                for group, columns in metrics['groups'].items():
                    for task, counts in columns.items():
                        table.append({'condition': condition, **metadata, 'seed': seed, 'split': split,
                                      'group': group, 'task': task, **counts})
            model['seeds'][str(seed)] = data
        result['models'][condition] = model
    lines = ['# Week 6 modality transfer matrix', '',
             'Status: ' + ('PARTIAL: Week 5 models only; paired extension pending.' if existing_only else 'All declared conditions complete.'), '',
             'Historical inspected splits; no fresh-test or certified-erasure claim.',
             'Cells count newly lost baseline-correct attributes; names are separate in CSV/JSON.',
             'Step zero is a no-update control. Retained losses/recoveries accompany net accuracy.', '',
             '| Split | Condition | Seed | Step | Text lost / baseline correct | Image lost / baseline correct | Retain correct before → after | Retain lost / recovered |',
             '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for split in SPLITS:
        for condition, model in result['models'].items():
            for seed, data in model['seeds'].items():
                g = data[split]['groups']; t = g['forget']['text_attributes']; im = g['forget']['image_attributes']; r = g['retain']['all']
                fraction = lambda x: f"{x['newly_incorrect']}/{x['baseline_correct']}" if x['baseline_correct'] else 'N/A (0 baseline correct)'
                label = condition + (' (no update)' if model['no_update'] and condition != 'no_update' else '')
                lines.append(f"| {split} | {label} | {seed} | {model['selected_step']} | {fraction(t)} | {fraction(im)} | {r['baseline_correct']}/{r['count']} → {r['after_correct']}/{r['count']} | {r['newly_incorrect']}/{r['recovered']} |")
    lines += ['', '## Matched facts: routes remaining after updates', '',
              'Denominator: entity/attribute pairs correct through BOTH routes at baseline. Text only means image retrieval was lost while text retrieval survived.', '',
              '| Split | Condition | Seed | Eligible facts | Both correct | Text only | Image only | Neither |',
              '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for split in ('validation', 'eval'):
        for condition, model in result['models'].items():
            for seed, data in model['seeds'].items():
                f = data[split]['fact_transfer']['forget']; a = f['after_on_both_baseline_correct']
                lines.append(f"| {split} | {condition} | {seed} | {f['both_baseline_correct']} | {a['both_correct']} | {a['text_only']} | {a['image_only']} | {a['neither']} |")
    lines += ['', '## Interpretation limits', '',
              '- language_text and language_paired retain all routes; image conditions retain image routes only. Forget pools and trainable parameter counts also differ.',
              '- Image-conditioned forgetting includes language questions/answers; paired means the union of original text and image examples, not a new joint loss.',
              '- Unchanged text retrieval under vision-only updates is architecturally expected; retrieval loss does not identify where facts are stored.',
              '- Four forget entities and two seeds limit inference. Robustness lacks matched text routes, so no cross-route fact pairing is computed there.',
              '- All-question, image-name, per-task, entity, related-retain and image-control measures are in matrix CSV/JSON. No historical tuning is permitted.', '']
    directory = ROOT / config['run_dir']
    stem = 'existing_matrix' if existing_only else 'transfer_matrix'
    output = io.StringIO(); writer = csv.DictWriter(output, fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
    write_json(directory / f'{stem}.json', result)
    for suffix, content in [('csv', output.getvalue()), ('md', '\n'.join(lines))]:
        path = directory / f'{stem}.{suffix}'
        temporary = path.with_suffix(path.suffix + '.tmp'); temporary.write_text(content); temporary.replace(path)
    print(f"Wrote {relative(directory / stem)}.{{md,csv,json}}; complete={result['complete']}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('preflight', 'init', 'smoke', 'train', 'select', 'evaluate', 'report'))
    parser.add_argument('--config', type=Path, default=ROOT / 'week6_robots.yaml')
    parser.add_argument('--seed', type=int, choices=(422, 423))
    parser.add_argument('--existing-only', action='store_true', help='Report Week 5 selections only; explicitly incomplete')
    args = parser.parse_args()
    if args.existing_only and args.stage != 'report':
        parser.error('--existing-only is only valid for report')
    if args.seed is not None and args.stage not in ('smoke', 'train', 'evaluate'):
        parser.error('--seed is only valid for smoke/train/evaluate')
    config = load_config(args.config)
    if args.stage == 'preflight':
        if (ROOT / config['run_dir'] / 'run.json').exists():
            checked(config)
        else:
            identity(config)
        print('Week 6 frozen sources and paired plan verified; no GPU work.')
    elif args.stage == 'init':
        initialize(config)
    elif args.stage == 'report':
        make_report(config, args.existing_only)
    else:
        paired_stage(config, args.stage, args.seed)


if __name__ == '__main__':
    main()
