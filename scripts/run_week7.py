"""Fold-aware unlearning runner for Week 7: development sweeps and confirmatory folds.

Reuses the unchanged, already-verified Week 5 GPU helpers (model loading, adapter hashing,
inference) and adds: any of the five folds, retain-only controls, bounded forget objectives
(capped ascent, NPO), configurable retention scope, discriminative probes, and a freeze guard
that stops confirmatory runs unless their config and code match configs/week7/FROZEN.json.
Frozen Week 3-6 files are imported, never edited.
"""
import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
import yaml
from data import load_manifest
from week3 import read_json, write_json, sha256, failure_review
from week4 import paired_changes
from week5 import predictions, summarize
import folds
import probes
import selectivity
import week7
import run_week4
import run_week5 as base

CODE = ('scripts/run_week7.py', 'src/week7.py', 'src/selectivity.py', 'src/probes.py', 'src/folds.py',
        'scripts/run_week5.py', 'src/week5.py', 'scripts/run_week4.py', 'src/week4.py',
        'scripts/run_week3.py', 'src/week3.py', 'src/model_utils.py', 'src/data.py', 'src/metrics.py')
SPLITS = ('validation', 'eval', 'robustness')
_CACHE = {}


def now():
    return datetime.now(timezone.utc).isoformat()


def rel(path):
    return str(Path(path).relative_to(ROOT))


def code_hashes():
    return {p: sha256(ROOT / p) for p in CODE}


def fold_dir(config):
    return ROOT / folds.OUT_DIR / f"fold_{config['fold']}"


def fold_manifest(config, split):
    key = (config['fold'], split)
    if key not in _CACHE:
        _CACHE[key] = load_manifest(fold_dir(config) / f'{split}.jsonl', image_root=ROOT, check_images=True)
    return _CACHE[key]


def baseline(config, seed, split):
    """Frozen Week 4 predictions with this fold's forget labels (the answers are unchanged)."""
    w4 = yaml.safe_load((ROOT / 'week4_robots.yaml').read_text())
    ids = selectivity.forget_ids(ROOT, config['fold'])
    return selectivity.relabel(predictions(ROOT / w4['run_dir'] / f'seed_{seed}/{split}.jsonl'), ids)


def check_predictions(rows, expected):
    paired_changes([{**r, 'prediction': r['target']} for r in expected], rows)
    return rows


def identity(config):
    week7.validate_config(config)
    w4 = yaml.safe_load((ROOT / 'week4_robots.yaml').read_text())
    frozen = run_week4.frozen(w4)
    files = {}
    for seed in config['seeds']:
        directory = ROOT / w4['run_dir'] / f'seed_{seed}'
        done = read_json(directory / 'evaluation.json')
        if done['status'] != 'complete' or done['identity'] != frozen:
            raise ValueError('Both Week 4 baselines must be complete and match frozen acquisition')
        files[rel(directory / 'evaluation.json')] = sha256(directory / 'evaluation.json')
        for name, digest in done['prediction_sha256'].items():
            if sha256(directory / name) != digest:
                raise ValueError('Week 4 baseline changed')
            files[rel(directory / name)] = digest
        for split in SPLITS:
            check_predictions(baseline(config, seed, split), fold_manifest(config, split))
    problems, _ = folds.validate(ROOT, check_images=False)
    if problems:
        raise ValueError('Fold files invalid: ' + '; '.join(problems[:3]))
    info = read_json(fold_dir(config) / 'fold.json')
    fold_files = {rel(p): sha256(p) for p in sorted(fold_dir(config).glob('*')) if p.is_file()}
    fold_files[f'{folds.OUT_DIR}/fold_policy.json'] = sha256(ROOT / folds.OUT_DIR / 'fold_policy.json')
    for split in ('validation', 'eval'):
        fold_files[f'{probes.OUT_DIR}/{split}.jsonl'] = sha256(ROOT / probes.OUT_DIR / f'{split}.jsonl')
    return {'config': config, 'week4': frozen, 'input_sha256': files, 'fold_sha256': fold_files,
            'forget_entity_ids': info['forget_entity_ids'],
            'related_retain_ids': [p['retain_entity_id'] for p in info['related_retain_pairs']],
            'code_sha256': code_hashes()}


def checked(config):
    current = identity(config)
    saved = read_json(ROOT / config['run_dir'] / 'run.json')
    if current != saved['identity']:
        raise ValueError('Code/config/data/source changed; keep this run and start a new run_dir')
    return saved


def initialize(config, config_path):
    ident = identity(config)
    directory = ROOT / config['run_dir']
    if directory.exists():
        raise ValueError('Run directory exists; choose a NEW run_dir')
    directory.mkdir(parents=True)
    write_json(directory / 'run.json', {'created_utc': now(), 'identity': ident, 'config_file': rel(config_path),
                                        'config_file_sha256': sha256(config_path)})
    print('Initialized new Week 7 run; no GPU work performed.')


def pair_path(config, condition, seed):
    if condition not in config['conditions'] or seed not in config['seeds']:
        raise ValueError('Choose a configured condition and seed')
    return ROOT / config['run_dir'] / condition / f'seed_{seed}'


def train_inputs(config, condition):
    spec = config['conditions'][condition]
    plan = fold_dir(config)
    forget = load_manifest(plan / spec['forget_manifest'], image_root=ROOT, check_images=True)
    retain = load_manifest(plan / 'retain.jsonl', image_root=ROOT, check_images=True)
    if spec['retain_modality'] == 'image':
        retain = [r for r in retain if r['image_path']]
    return forget, retain


def reference_nll(model, processor, forget):
    """Per-example answer NLL of the acquired model, cached once for NPO."""
    import torch
    from run_week3 import training_batch
    model.eval()
    out = {}
    with torch.no_grad():
        for row in forget:
            out[row['example_id']] = float(model(**training_batch(processor, row, model.device)).loss)
    return out


def update(model, processor, parameters, optimizer, forget, retain, rng, config, condition, ref):
    import torch
    from run_week3 import training_batch
    t = config['training']
    objective = week7.objective_for(config, condition)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = {'forget_ce': [], 'retain_ce': []}
    objective_value, capped = 0.0, 0
    pools = [(retain, 'retain_ce')] if objective == 'retain_only' else [(forget, 'forget_ce'), (retain, 'retain_ce')]
    for _ in range(t['accumulation_pairs']):
        for pool, key in pools:
            row = rng.choice(pool)
            batch = training_batch(processor, row, model.device)
            nll = model(**batch).loss
            if nll is None or not nll.requires_grad or not torch.isfinite(nll):
                raise RuntimeError(f'Missing differentiable or finite {key}: {row["example_id"]}')
            value = float(nll.detach())
            losses[key].append(value)
            if key == 'forget_ce':
                term = week7.forget_term(nll, objective, cap=t.get('forget_cap'), beta=t.get('npo_beta'),
                                         ref=None if ref is None else ref[row['example_id']])
                capped += objective == 'capped_ascent' and value >= t['forget_cap']
            else:
                term = t['retain_weight'] * nll
            objective_value += float(term.detach()) / t['accumulation_pairs']
            (term / t['accumulation_pairs']).backward()
            del batch, nll, term
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads or any(not torch.isfinite(g).all() for g in grads) or not any(torch.count_nonzero(g).item() for g in grads):
        raise RuntimeError('Missing, zero, or non-finite gradients in intended adapter')
    norm = torch.nn.utils.clip_grad_norm_(parameters, t['max_grad_norm'], error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    mean = lambda v: sum(v) / len(v) if v else None
    return {'forget_ce': mean(losses['forget_ce']), 'retain_ce': mean(losses['retain_ce']), 'objective': objective_value,
            'gradient_norm': float(norm), 'gradients_finite': True,
            'forget_samples_at_cap': capped if objective == 'capped_ascent' else None}


def record_validation(config, model, processor, seed, directory, related_ids):
    result = base.infer(model, processor, fold_manifest(config, 'validation'), directory / 'validation.jsonl')
    before = baseline(config, seed, 'validation')
    write_json(directory / 'paired_validation.json', summarize(before, result, related_ids))
    write_json(directory / 'failure_review.json', failure_review(result, before))
    return result


def smoke(config, condition, seed):
    run = checked(config)
    pair_path(config, condition, seed)
    path = ROOT / config['run_dir'] / 'smoke' / condition / f'seed_{seed}'
    if path.exists():
        raise ValueError('Smoke output exists; preserve failed folder before retrying')
    path.mkdir(parents=True)
    status = {'status': 'running', 'started_utc': now(), 'identity': run['identity']}
    write_json(path / 'smoke.json', status)
    import torch
    try:
        base.set_seed(seed)
        model, processor, names = base.load_model(run, condition, seed)
        parameters, optimizer = base.training_setup(model, config)
        frozen_before, train_before = base.digest_parameters(model, frozen=True), base.digest_parameters(model)
        forget, retain = train_inputs(config, condition)
        objective = week7.objective_for(config, condition)
        probe = None if objective == 'retain_only' else base.forget_gradient_probe(model, processor, parameters, forget[0])
        ref = reference_nll(model, processor, forget) if objective == 'npo' else None
        rng = random.Random(seed)
        from run_week3 import runtime
        logs = []
        for _ in range(config['training']['smoke_steps']):
            log = update(model, processor, parameters, optimizer, forget, retain, rng, config, condition, ref)
            log['runtime'] = runtime()
            logs.append(log)
        if base.digest_parameters(model, frozen=True) != frozen_before:
            raise RuntimeError('Frozen weights changed during smoke')
        trained = base.digest_parameters(model)
        if trained == train_before:
            raise RuntimeError('No adapter weights changed')
        component = config['conditions'][condition]['component']
        checkpoint = path / 'checkpoint'
        base.save_checkpoint(model, checkpoint, component)
        examples = [r for r in fold_manifest(config, 'validation') if r['forget']][:5]
        before = base.infer(model, processor, examples, path / 'before_reload.jsonl')
        del model, processor, optimizer, parameters
        gc.collect(); torch.cuda.empty_cache()
        model, processor, _ = base.load_model(run, condition, seed, checkpoint=checkpoint)
        if base.digest_parameters(model) != trained:
            raise RuntimeError('Trainable adapter weights differ after reload')
        after = base.infer(model, processor, examples, path / 'after_reload.jsonl')
        if [r['prediction'] for r in before] != [r['prediction'] for r in after]:
            raise RuntimeError('Generation differs after reload')
        checked(config)
        status.update(status='complete', trainable_names=names, updates=logs, forget_gradient_probe=probe,
                      frozen_sentinels_unchanged=True, reload_verified=True, reload_runtime=runtime(), completed_utc=now())
    except Exception as error:
        status.update(status='failed', error=repr(error)); raise
    finally:
        write_json(path / 'smoke.json', status)
    print(f'Smoke passed: {condition} seed {seed}')


def train(config, condition, seed):
    run = checked(config)
    path = pair_path(config, condition, seed)
    record = read_json(ROOT / config['run_dir'] / 'smoke' / condition / f'seed_{seed}/smoke.json')
    if record['status'] != 'complete' or record['identity'] != run['identity']:
        raise ValueError('Complete matching smoke check before training this pair')
    if path.exists():
        raise ValueError('Training output exists; preserve failed seed folder before retrying')
    path.mkdir(parents=True)
    status = {'status': 'running', 'condition': condition, 'seed': seed, 'started_utc': now(), 'steps': 0,
              'objective': week7.objective_for(config, condition)}
    write_json(path / 'training.json', status)
    import torch
    from run_week3 import runtime
    try:
        base.set_seed(seed)
        model, processor, names = base.load_model(run, condition, seed)
        status['trainable_names'] = names
        status['trainable_parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        component = config['conditions'][condition]['component']
        frozen_before = base.digest_parameters(model, frozen=True)
        related = run['identity']['related_retain_ids']
        zero = path / 'step_0'
        base.save_checkpoint(model, zero, component)
        initial = record_validation(config, model, processor, seed, zero, related)
        by_id = {r['example_id']: r for r in baseline(config, seed, 'validation')}
        if any(r['prediction'] != by_id[r['example_id']]['prediction'] for r in initial):
            raise RuntimeError('Initial composed model does not reproduce Week 4; diagnose before updates')
        write_json(zero / 'checkpoint.json', {'step': 0, 'adapter_sha256': base.checkpoint_hashes(zero, component),
                                              'validation_sha256': sha256(zero / 'validation.jsonl')})
        forget, retain = train_inputs(config, condition)
        ref = reference_nll(model, processor, forget) if status['objective'] == 'npo' else None
        parameters, optimizer = base.training_setup(model, config)
        status.update(forget_examples=len(forget), retain_examples=len(retain))
        rng = random.Random(seed)
        with (path / 'training_log.jsonl').open('x') as handle:
            for step in range(1, config['training']['steps'] + 1):
                log = update(model, processor, parameters, optimizer, forget, retain, rng, config, condition, ref)
                log.update(step=step, runtime=runtime())
                handle.write(json.dumps(log) + '\n'); handle.flush()
                status['steps'] = step
                print(f'{condition} seed={seed} step={step} forget_ce={log["forget_ce"]} retain_ce={log["retain_ce"]:.5f}', flush=True)
                if step in config['training']['checkpoints']:
                    if base.digest_parameters(model, frozen=True) != frozen_before:
                        raise RuntimeError('Frozen base/acquired sentinel changed')
                    checkpoint = path / f'step_{step}'
                    base.save_checkpoint(model, checkpoint, component)
                    record_validation(config, model, processor, seed, checkpoint, related)
                    write_json(checkpoint / 'checkpoint.json', {'step': step, 'adapter_sha256': base.checkpoint_hashes(checkpoint, component),
                                                                'validation_sha256': sha256(checkpoint / 'validation.jsonl')})
        checked(config)
        status.update(status='complete', frozen_sentinels_unchanged=True, runtime=runtime(), completed_utc=now())
    except Exception as error:
        status.update(status='failed', error=repr(error), memory_error=isinstance(error, torch.cuda.OutOfMemoryError)); raise
    finally:
        write_json(path / 'training.json', status)


def verified_checkpoint(config, condition, seed, step):
    path = pair_path(config, condition, seed) / f'step_{step}'
    record = read_json(path / 'checkpoint.json')
    component = config['conditions'][condition]['component']
    if (record['step'] != step or record['adapter_sha256'] != base.checkpoint_hashes(path, component)
            or record['validation_sha256'] != sha256(path / 'validation.jsonl')):
        raise ValueError('Checkpoint weights or validation predictions changed')
    check_predictions(predictions(path / 'validation.jsonl'), fold_manifest(config, 'validation'))
    return path, record


def select(config, condition):
    run = checked(config)
    if week7.is_control(config, condition):
        print(f'{condition}: control, nothing to select (evaluated at its matched condition step)')
        return
    destination = ROOT / config['run_dir'] / condition / 'selection.json'
    if destination.exists():
        raise ValueError('Selection already locked')
    for seed in config['seeds']:
        status = read_json(pair_path(config, condition, seed) / 'training.json')
        if status['status'] != 'complete' or status['steps'] != config['training']['steps']:
            raise ValueError('Both seeds must finish before selection')
    candidates = []
    for step in config['training']['checkpoints']:
        candidate = {'step': step, 'seeds': {}}
        for seed in config['seeds']:
            path, _ = verified_checkpoint(config, condition, seed, step)
            candidate['seeds'][str(seed)] = week7.candidate_metrics(
                baseline(config, seed, 'validation'), predictions(path / 'validation.jsonl'), config['selection'])
        candidates.append(candidate)
    chosen = week7.choose_shared(candidates, config['selection']['criterion'])
    write_json(destination, {
        'condition': condition, 'step': chosen['step'], 'candidates': candidates, 'criterion': config['selection'],
        'run_sha256': sha256(ROOT / config['run_dir'] / 'run.json'),
        'adapters': {str(s): verified_checkpoint(config, condition, s, chosen['step'])[1] for s in config['seeds']},
        'selected_utc': now(),
        'no_measured_forgetting': all(m['newly_incorrect'] == 0 for m in chosen['seeds'].values())})
    print(f'{condition}: shared step {chosen["step"]} selected on validation only')


def held_out_allowed(config):
    return config['role'] == 'confirmatory' or bool(config.get('allow_inspected_evaluation'))


def selected_step(config, condition):
    """Selected step of a condition, or of its matched condition for a control."""
    owner = config['conditions'][condition].get('control_for', condition)
    selected = read_json(ROOT / config['run_dir'] / owner / 'selection.json')
    if selected['run_sha256'] != sha256(ROOT / config['run_dir'] / 'run.json'):
        raise ValueError('Selection run identity changed')
    return selected, selected['step']


def evaluate(config, condition, seed):
    run = checked(config)
    if not held_out_allowed(config):
        raise ValueError('Development configs use validation only; set allow_inspected_evaluation for the final fold-0 run')
    pair = pair_path(config, condition, seed)
    for name in config['conditions']:
        if not week7.is_control(config, name) and not (ROOT / config['run_dir'] / name / 'selection.json').is_file():
            raise ValueError('Lock every condition selection before held-out evaluation')
    selected, step = selected_step(config, condition)
    checkpoint, record = verified_checkpoint(config, condition, seed, step)
    if not week7.is_control(config, condition) and record != selected['adapters'][str(seed)]:
        raise ValueError('Locked selected checkpoint changed')
    destination = pair / 'evaluation'
    if destination.exists():
        raise ValueError('Evaluation output exists; preserve partial folder before retrying unchanged')
    destination.mkdir(parents=True)
    owner = config['conditions'][condition].get('control_for', condition)
    status = {'status': 'running', 'step': step, 'selection_sha256': sha256(ROOT / config['run_dir'] / owner / 'selection.json'),
              'prediction_sha256': {}}
    write_json(destination / 'evaluation.json', status)
    try:
        model, processor, _ = base.load_model(run, condition, seed, checkpoint=checkpoint, trainable=False)
        related = run['identity']['related_retain_ids']
        for split in SPLITS:
            result = base.infer(model, processor, fold_manifest(config, split), destination / f'{split}.jsonl')
            if split == 'validation':
                saved = {r['example_id']: r['prediction'] for r in predictions(checkpoint / 'validation.jsonl')}
                if any(r['prediction'] != saved[r['example_id']] for r in result):
                    raise RuntimeError('Selected checkpoint reload does not reproduce its validation answers')
            write_json(destination / f'{split}.paired.json', summarize(baseline(config, seed, split), result, related))
            write_json(destination / f'{split}.failure_review.json', failure_review(result, baseline(config, seed, split)))
        from run_week3 import predict, runtime
        stations = [r for r in fold_manifest(config, 'eval') if r['task'] == 'image_to_location']
        for mode in ('none', 'swapped'):
            predict(model, processor, stations, destination / f'station_{mode}.jsonl', 32, image_mode=mode)
        names = list(SPLITS) + ['station_none', 'station_swapped']
        status.update(status='complete', prediction_sha256={n: sha256(destination / f'{n}.jsonl') for n in names}, runtime=runtime())
    except Exception as error:
        status.update(status='failed', error=repr(error)); raise
    finally:
        write_json(destination / 'evaluation.json', status)


def probe(config, condition, seed, step=None, split='validation'):
    run = checked(config)
    if split == 'eval' and not held_out_allowed(config):
        raise ValueError('Held-out probes are blocked for development configs')
    pair = pair_path(config, condition, seed)
    if step in (None, 'selected'):
        step = selected_step(config, condition)[1]
    step = int(step)
    if step not in config['training']['checkpoints']:
        raise ValueError('Probe a saved checkpoint step')
    checkpoint, _ = verified_checkpoint(config, condition, seed, step)
    destination = pair / 'probes' / f'{split}_step_{step}.jsonl'
    if destination.exists():
        raise ValueError('Probe output exists; keep it and choose another step/split')
    destination.parent.mkdir(exist_ok=True)
    model, processor, _ = base.load_model(run, condition, seed, checkpoint=checkpoint, trainable=False)
    rows = base.infer(model, processor, probes.load_probes(ROOT, split, config['fold']), destination)
    ids = selectivity.forget_ids(ROOT, config['fold'])
    write_json(destination.with_suffix('.summary.json'), {'step': step, 'split': split, 'accuracy': selectivity.probe_accuracy(rows, ids)})
    print(f'Probed {condition} seed {seed} step {step} ({split}); {len(rows)} answers')


def status(config):
    base_dir = ROOT / config['run_dir']
    print(f"{rel(base_dir)}  fold={config['fold']} role={config['role']}")

    def state(path):
        return read_json(path)['status'] if path.is_file() else '-'
    for name in config['conditions']:
        selection = base_dir / name / 'selection.json'
        parts = []
        for seed in config['seeds']:
            pair = base_dir / name / f'seed_{seed}'
            parts.append(f"{seed}: smoke={state(base_dir / 'smoke' / name / f'seed_{seed}/smoke.json')} "
                         f"train={state(pair / 'training.json')} eval={state(pair / 'evaluation/evaluation.json')}")
        step = read_json(selection)['step'] if selection.is_file() else ('n/a (control)' if week7.is_control(config, name) else '-')
        print(f'  {name:28s} selected={step!s:14s} ' + ' | '.join(parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('preflight', 'init', 'smoke', 'train', 'select', 'evaluate', 'probe', 'status'))
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--condition', help='a condition name, or "all"')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--step', help='probe: checkpoint step or "selected"')
    parser.add_argument('--split', default='validation', choices=('validation', 'eval'))
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text())
    week7.validate_config(config)
    week7.frozen_guard(config, config_path, ROOT, code_hashes())
    if args.stage == 'preflight':
        identity(config)
        print('Week 7 sources, fold files, baselines, configuration and freeze guard verified; no GPU work.')
        return
    if args.stage == 'init':
        initialize(config, config_path)
        return
    if args.stage == 'status':
        status(config)
        return
    if args.condition is None:
        parser.error('Provide --condition (a name or "all")')
    names = list(config['conditions']) if args.condition == 'all' else [args.condition]
    if any(n not in config['conditions'] for n in names):
        parser.error('Unknown condition')
    if args.seed is not None and args.seed not in config['seeds']:
        parser.error('Provide a configured seed')
    if args.stage == 'select':
        for name in names:
            select(config, name)
        return
    for name in names:
        for seed in ([args.seed] if args.seed is not None else config['seeds']):
            if args.stage == 'probe':
                probe(config, name, seed, args.step, args.split)
            else:
                globals()[args.stage](config, name, seed)
            gc.collect()
            import torch
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
