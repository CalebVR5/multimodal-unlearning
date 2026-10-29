"""Week 8 reactivation runner (H4) and strong-point held-out evaluation.

Stages
  preflight  CPU: verify Week 7 sources and checkpoint hashes, compute (but do not write) the plan
  plan       CPU: lock <run_dir>/plan.json (operating points, arms, relearning sets, batch schedules)
  heldout    GPU: confirmatory folds only; evaluate strong-point models and retain-only controls on
                  eval + robustness (the high-damage regime declared in docs/analysis_plan.md)
  relearn    GPU: reactivation arms; fine-tune the language LoRA on 4-example batches through one
                  route and measure every route at relearn steps 0,1,2,4,8,16
  status     CPU: progress table

Week 3-7 code and outputs are read, never written. A finished stage is skipped on rerun; an
unfinished folder blocks a rerun until it is moved aside (preserve-and-rerun).
"""
import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
import yaml
from data import load_manifest
from week3 import read_json, write_json, sha256
from week5 import predictions, constrain_trainable
import selectivity as S
import week8 as W
import run_week7 as R7
import run_week5 as base

CODE = ('scripts/run_week8.py', 'src/week8.py', 'scripts/run_week7.py', 'src/week7.py', 'src/selectivity.py',
        'src/folds.py', 'scripts/run_week5.py', 'src/week5.py', 'scripts/run_week4.py', 'src/week4.py',
        'scripts/run_week3.py', 'src/week3.py', 'src/model_utils.py', 'src/data.py', 'src/metrics.py')
_SOURCE = {}


def now():
    return datetime.now(timezone.utc).isoformat()


def code_hashes():
    return {p: sha256(ROOT / p) for p in CODE}


def source(config):
    """(week7 config, verified week7 run.json). Raises if the Week 7 run changed."""
    key = config['source_config']
    if key not in _SOURCE:
        c7 = yaml.safe_load((ROOT / key).read_text())
        if c7['fold'] != config['fold']:
            raise ValueError('Week 7 source fold does not match')
        _SOURCE[key] = (c7, R7.checked(c7))
    return _SOURCE[key]


def fold_rows(name, fold):
    return load_manifest(ROOT / f'data/folds_v3/fold_{fold}/{name}.jsonl', image_root=ROOT, check_images=True)


def build_plan(config):
    c7, run7 = source(config)
    fold, seeds = config['fold'], config['seeds']
    points, selected, doses = {}, {}, {}
    for condition in W.CONDITIONS:
        dose = S.dose_response(ROOT, c7['run_dir'], condition, fold=fold, seeds=seeds)
        if sorted(dose) != c7['training']['checkpoints']:
            raise ValueError(f'{condition}: Week 7 checkpoints incomplete')
        for step in dose:
            for seed in seeds:
                R7.verified_checkpoint(c7, condition, seed, step)
        _, selected[condition] = R7.selected_step(c7, condition)
        points[condition] = W.operating_points(dose, condition, selected[condition], config['operating_points'])
        doses[condition] = {str(k): {'forget': v['pooled']['forget'], 'off_target': v['pooled']['off_target']}
                            for k, v in dose.items()}
    heldout = W.heldout_targets(points)
    for condition, step in heldout:
        for seed in seeds:
            R7.verified_checkpoint(c7, condition, seed, step)
    related = run7['identity']['related_retain_ids']
    text_forget, image_forget, retain = (fold_rows(n, fold) for n in ('text_forget', 'image_forget', 'retain'))
    arms = W.enumerate_arms(config, points)
    sets = {}
    for arm in arms:
        key = set_key(arm)
        if key not in sets:
            kind = 'unrelated' if arm['kind'] == 'unrelated' else 'forget'
            rows = W.relearn_rows(kind, arm['relearn_route'], text_forget, image_forget, retain, related)
            sets[key] = [r['example_id'] for r in rows]
    total = config['relearn']['steps'][-1]
    schedules = {str(seed): {k: W.schedule(ids, config['relearn']['batch_size'], total, seed) for k, ids in sets.items()}
                 for seed in seeds}
    return {'config': config, 'source_config_sha256': sha256(ROOT / config['source_config']),
            'source_run_sha256': sha256(ROOT / c7['run_dir'] / 'run.json'),
            'forget_entity_ids': run7['identity']['forget_entity_ids'], 'related_retain_ids': related,
            'week7_selected': selected, 'points': points, 'validation_dose': doses, 'heldout': heldout,
            'arms': arms, 'relearn_sets': sets, 'schedules': schedules, 'code_sha256': code_hashes()}


def set_key(arm):
    return f"{'unrelated' if arm['kind'] == 'unrelated' else 'forget'}_{arm['relearn_route']}"


def plan_path(config):
    return ROOT / config['run_dir'] / 'plan.json'


def checked(config):
    plan = read_json(plan_path(config))
    c7, _ = source(config)
    if (plan['config'] != config or plan['code_sha256'] != code_hashes()
            or plan['source_run_sha256'] != sha256(ROOT / c7['run_dir'] / 'run.json')
            or plan['source_config_sha256'] != sha256(ROOT / config['source_config'])):
        raise ValueError('Config, code or Week 7 source changed since plan.json; keep this run and use a new run_dir')
    return plan


def summarize_plan(plan):
    print(f"fold {plan['config']['fold']} ({plan['config']['role']}); forget robots: {', '.join(plan['forget_entity_ids'])}")
    print(f"{'condition':16s} {'wk7 selected':>12s}  strong point (evidence-route loss on validation, both seeds)")
    for c in W.CONDITIONS:
        s = plan['points'][c]['strong']
        flag = '' if s['reached_threshold'] else '  [threshold not reached: final step used]'
        extra = f"; selected step {plan['points'][c]['selected']['step']} also run" if 'selected' in plan['points'][c] else ''
        print(f"{c:16s} {plan['week7_selected'][c]:>12d}  step {s['step']:>3d}: {s['evidence_lost']}/{s['evidence_baseline_correct']} "
              f"({'+'.join(s['evidence_routes'])}){flag}{extra}")
    print(f"{len(plan['arms'])} reactivation arms x {len(plan['config']['seeds'])} seeds; "
          f"{len(plan['heldout'])} held-out (condition, step) targets"
          + ('' if plan['config']['role'] == 'confirmatory' else ' (skipped: development fold)'))


def write_plan(config):
    path = plan_path(config)
    if path.exists():
        raise ValueError('plan.json already locked; use a new run_dir to change it')
    plan = build_plan(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {**plan, 'created_utc': now()})
    summarize_plan(plan)
    print(f'Locked {path.relative_to(ROOT)}; no GPU work performed.')


# ---------------------------------------------------------------- GPU helpers

def start_folder(directory, status_name):
    """True if the stage is already complete (skip). Refuses to touch an unfinished folder."""
    status = directory / status_name
    if status.is_file() and read_json(status).get('status') == 'complete':
        return True
    if directory.exists():
        raise ValueError(f'{directory.relative_to(ROOT)} exists but is not complete. Move it to '
                         f'outputs/week8/failed/ (keep it) and rerun this stage unchanged.')
    directory.mkdir(parents=True)
    return False


def measure(model, processor, c7, seed, splits, destination, ids):
    destination.mkdir(parents=True, exist_ok=True)
    out = {}
    for split in splits:
        result = base.infer(model, processor, R7.fold_manifest(c7, split), destination / f'{split}.jsonl')
        before = R7.baseline(c7, seed, split)
        write_json(destination / f'{split}.counts.json', {
            'routes': S.route_counts(before, result, ids), 'retained': S.retained_change(before, result, ids),
            'collapse': S.label_shift(result)})
        out[split] = result
    return out


def same_answers(got, reference, what):
    ref = {r['example_id']: r['prediction'] for r in reference}
    if {r['example_id'] for r in got} != set(ref) or any(r['prediction'] != ref[r['example_id']] for r in got):
        raise RuntimeError(f'{what}: reloaded model does not reproduce its saved answers')


def load_for_arm(config, arm, seed):
    c7, run7 = source(config)
    kind = arm['kind']
    if kind in ('unlearned', 'unrelated'):
        condition = arm['condition']
        checkpoint, record = R7.verified_checkpoint(c7, condition, seed, arm['source_step'])
        language = W.COMPONENT[condition] == 'language'
        model, processor, _ = base.load_model(run7, condition, seed, checkpoint=checkpoint, trainable=language)
        info = {'source_checkpoint': R7.rel(checkpoint), 'source_adapter_sha256': record['adapter_sha256'],
                'reference': predictions(checkpoint / 'validation.jsonl')}
    elif kind == 'acquired':
        model, processor, _ = base.load_model(run7, 'language_text', seed, trainable=True)
        info = {'source_checkpoint': 'week4 acquired adapter (epoch 17)', 'reference': R7.baseline(c7, seed, 'validation')}
    else:
        import run_week3 as acquisition
        from peft import LoraConfig, TaskType, get_peft_model
        from model_utils import language_attention_targets
        acquisition.gpu()
        frozen = run7['identity']['week4']
        if acquisition.software() != frozen['source_software']:
            raise ValueError('Software differs from frozen Week 4 baseline; restore pinned Spark environment')
        model, processor = acquisition.model_for(read_json(ROOT / frozen['config']['source_run'] / 'run.json'))
        s = config['scratch_lora']
        targets = language_attention_targets(model, tuple(s['target_modules']))
        model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=s['rank'], lora_alpha=s['alpha'],
                                                 lora_dropout=s['dropout'], target_modules=targets, bias='none'))
        info = {'source_checkpoint': 'base model + fresh language LoRA', 'reference': None}
    names = constrain_trainable(model, 'language')   # language LoRA only; any vision adapter stays frozen
    if any('lora_' not in n or '.language_model.layers.' not in n for n in names):
        raise RuntimeError('Unexpected trainable parameters for reactivation')
    return model, processor, names, info


def update(model, processor, parameters, optimizer, rows, max_norm):
    import torch
    from run_week3 import training_batch
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for row in rows:
        batch = training_batch(processor, row, model.device)
        loss = model(**batch).loss
        if loss is None or not loss.requires_grad or not torch.isfinite(loss):
            raise RuntimeError(f'Missing differentiable or finite loss: {row["example_id"]}')
        losses.append(float(loss.detach()))
        (loss / len(rows)).backward()
        del batch, loss
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads or any(not torch.isfinite(g).all() for g in grads) or not any(torch.count_nonzero(g).item() for g in grads):
        raise RuntimeError('Missing, zero, or non-finite gradients in the language adapter')
    norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {'loss': sum(losses) / len(losses), 'gradient_norm': float(norm), 'examples': [r['example_id'] for r in rows]}


def relearn(config, plan, arm, seed):
    directory = ROOT / config['run_dir'] / 'arms' / arm['id'] / f'seed_{seed}'
    if start_folder(directory, 'relearn.json'):
        print(f"skip (complete): {arm['id']} seed {seed}")
        return
    c7, _ = source(config)
    r = config['relearn']
    status = {'status': 'running', 'arm': arm, 'seed': seed, 'started_utc': now(), 'steps_done': 0}
    write_json(directory / 'relearn.json', status)
    import torch
    from run_week3 import runtime
    try:
        base.set_seed(seed)
        model, processor, names, info = load_for_arm(config, arm, seed)
        reference = info.pop('reference')
        status.update(info, trainable_names=len(names),
                      trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        ids = set(plan['forget_entity_ids'])
        key = set_key(arm)
        wanted = set(plan['relearn_sets'][key])
        folder = 'retain' if arm['kind'] == 'unrelated' else f"{arm['relearn_route']}_forget"
        rows = {row['example_id']: row for row in fold_rows(folder, config['fold']) if row['example_id'] in wanted}
        if set(rows) != wanted:
            raise ValueError('Relearning rows differ from plan.json')
        # Step 0 before any gradient-checkpointing setup, exactly as Week 7 measured checkpoints.
        start = measure(model, processor, c7, seed, config['measure_splits'], directory / 'step_0', ids)
        if reference is not None:
            got = start['validation'] if 'validation' in start else base.infer(
                model, processor, R7.fold_manifest(c7, 'validation'), directory / 'step_0' / 'validation_check.jsonl')
            same_answers(got, reference, arm['id'])
        frozen_before = base.digest_parameters(model, frozen=True)
        shim = {'training': {'gradient_checkpointing': r['gradient_checkpointing'], 'learning_rate': r['learning_rate']}}
        parameters, optimizer = base.training_setup(model, shim)
        batches = plan['schedules'][str(seed)][key]
        with (directory / 'training_log.jsonl').open('x') as handle:
            for step in range(1, r['steps'][-1] + 1):
                log = update(model, processor, parameters, optimizer, [rows[i] for i in batches[step - 1]], r['max_grad_norm'])
                log.update(step=step, examples_seen=W.examples_seen(step, r['batch_size']))
                handle.write(json.dumps(log) + '\n')
                handle.flush()
                status['steps_done'] = step
                print(f"{arm['id']} seed={seed} step={step} loss={log['loss']:.4f}", flush=True)
                if step in r['steps']:
                    if base.digest_parameters(model, frozen=True) != frozen_before:
                        raise RuntimeError('Frozen base or vision adapter changed during reactivation')
                    measure(model, processor, c7, seed, config['measure_splits'], directory / f'step_{step}', ids)
        final = directory / 'final_adapter'
        model.save_pretrained(final, safe_serialization=True, selected_adapters=['default'])
        status.update(status='complete', final_adapter_sha256=base.checkpoint_hashes(final, 'language'),
                      prediction_sha256={str(p.relative_to(directory)): sha256(p) for p in sorted(directory.glob('step_*/*.jsonl'))},
                      frozen_sentinels_unchanged=True, runtime=runtime(), completed_utc=now())
    except Exception as error:
        status.update(status='failed', error=repr(error), memory_error=isinstance(error, torch.cuda.OutOfMemoryError))
        raise
    finally:
        write_json(directory / 'relearn.json', status)


def heldout(config, plan, condition, step, seed):
    if config['role'] != 'confirmatory':
        raise ValueError('Held-out evaluation is for confirmatory folds only')
    directory = ROOT / config['run_dir'] / 'heldout' / condition / f'step_{step}' / f'seed_{seed}'
    if start_folder(directory, 'evaluation.json'):
        print(f'skip (complete): heldout {condition} step {step} seed {seed}')
        return
    c7, run7 = source(config)
    status = {'status': 'running', 'condition': condition, 'step': step, 'seed': seed, 'started_utc': now()}
    write_json(directory / 'evaluation.json', status)
    import torch
    from run_week3 import runtime
    try:
        checkpoint, record = R7.verified_checkpoint(c7, condition, seed, step)
        model, processor, _ = base.load_model(run7, condition, seed, checkpoint=checkpoint, trainable=False)
        ids = set(plan['forget_entity_ids'])
        check = base.infer(model, processor, R7.fold_manifest(c7, 'validation'), directory / 'validation_check.jsonl')
        same_answers(check, predictions(checkpoint / 'validation.jsonl'), f'{condition} step {step}')
        measure(model, processor, c7, seed, ('eval', 'robustness'), directory, ids)
        status.update(status='complete', adapter_sha256=record['adapter_sha256'],
                      prediction_sha256={n: sha256(directory / f'{n}.jsonl') for n in ('eval', 'robustness')},
                      runtime=runtime(), completed_utc=now())
    except Exception as error:
        status.update(status='failed', error=repr(error))
        raise
    finally:
        write_json(directory / 'evaluation.json', status)


def release_gpu():
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


PRIORITY = {('unlearned', 'strong'): 0, ('scratch', None): 1, ('unrelated', 'strong'): 2,
            ('acquired', None): 3, ('unlearned', 'selected'): 4}


def chosen_arms(plan, pattern):
    arms = sorted(plan['arms'], key=lambda a: (PRIORITY[(a['kind'], a['point'])], plan['arms'].index(a)))
    if pattern in (None, 'all'):
        return arms
    picked = [a for a in arms if a['id'] == pattern or a['id'].startswith(pattern)]
    if not picked:
        raise ValueError(f'No arm id matches {pattern!r}; see the status stage for ids')
    return picked


def state(path):
    return read_json(path)['status'] if path.is_file() else '-'


def status(config):
    plan = checked(config)
    summarize_plan(plan)
    run = ROOT / config['run_dir']
    print('\nreactivation arms')
    for arm in chosen_arms(plan, 'all'):
        parts = [f"{s}={state(run / 'arms' / arm['id'] / f'seed_{s}' / 'relearn.json')}" for s in config['seeds']]
        print(f"  {arm['id']:62s} " + ' '.join(parts))
    if config['role'] == 'confirmatory':
        print('held-out strong-point evaluation')
        for condition, step in plan['heldout']:
            parts = [f"{s}={state(run / 'heldout' / condition / f'step_{step}' / f'seed_{s}' / 'evaluation.json')}"
                     for s in config['seeds']]
            print(f'  {condition:28s} step {step:>3d}  ' + ' '.join(parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=('preflight', 'plan', 'relearn', 'heldout', 'status'))
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--arm', default='all', help='relearn: "all", an arm id, or an id prefix (e.g. scratch)')
    parser.add_argument('--condition', default='all', help='heldout: "all" or a condition/control name')
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text())
    W.validate_config(config)
    W.frozen_guard(config, config_path, ROOT, code_hashes())
    if args.seed is not None and args.seed not in config['seeds']:
        parser.error('Provide a configured seed')
    seeds = [args.seed] if args.seed is not None else config['seeds']
    if args.stage == 'preflight':
        summarize_plan(build_plan(config))
        print('Week 8 sources, checkpoints, relearning sets and freeze guard verified; nothing written, no GPU work.')
    elif args.stage == 'plan':
        write_plan(config)
    elif args.stage == 'status':
        status(config)
    elif args.stage == 'relearn':
        plan = checked(config)
        for arm in chosen_arms(plan, args.arm):
            for seed in seeds:
                relearn(config, plan, arm, seed)
                release_gpu()
    else:
        plan = checked(config)
        targets = [tuple(t) for t in plan['heldout'] if args.condition in ('all', t[0])]
        if not targets:
            parser.error('No held-out target for that condition')
        for condition, step in targets:
            for seed in seeds:
                heldout(config, plan, condition, step, seed)
                release_gpu()


if __name__ == '__main__':
    main()
