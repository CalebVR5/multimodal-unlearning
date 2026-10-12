"""Staged exploratory language/vision unlearning from frozen robot acquisition."""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import yaml
from data import load_manifest
from week3 import read_json, write_json, sha256, score, failure_review
from week5 import (validate_config, predictions, verify_prediction_file, summarize, candidate_metrics,
                   choose_shared, vision_targets, constrain_trainable, gradient_difference)
import run_week4


def now():
    return datetime.now(timezone.utc).isoformat()


def identity(config):
    validate_config(config)
    w4 = yaml.safe_load((ROOT / config['week4_config']).read_text())
    frozen = run_week4.frozen(w4)
    files = {}
    for seed in config['seeds']:
        directory = ROOT / config['baseline_dir'] / f'seed_{seed}'
        done = read_json(directory / 'evaluation.json')
        if done['status'] != 'complete' or done['identity'] != frozen:
            raise ValueError('Both Week 4 baselines must be complete and match frozen acquisition')
        files[str(directory.relative_to(ROOT) / 'evaluation.json')] = sha256(directory / 'evaluation.json')
        for name, digest in done['prediction_sha256'].items():
            path = directory / name
            if sha256(path) != digest:
                raise ValueError('Week 4 baseline changed')
            files[str(path.relative_to(ROOT))] = digest
        for split in w4['evaluation_splits']:
            verify_prediction_file(directory / f'{split}.jsonl', manifest(split))
    for name in ('text_forget', 'image_forget', 'paired_forget', 'retain'):
        path = ROOT / w4['plan_dir'] / f'{name}.jsonl'
        files[str(path.relative_to(ROOT))] = sha256(path)
    policy = read_json(ROOT / 'data/robots_v3/split_policy.json')
    return {'config': config, 'week4': frozen, 'input_sha256': files,
            'related_retain_ids': [p['retain_entity_id'] for p in policy['related_retain_pairs']],
            'code_sha256': {p: sha256(ROOT / p) for p in ('scripts/run_week5.py', 'src/week5.py', 'scripts/lora_smoke_test.py')}}


def manifest(split):
    return load_manifest(ROOT / f'data/manifests/v3/{split}.jsonl', image_root=ROOT, check_images=True)


def checked(config):
    current = identity(config)
    saved = read_json(ROOT / config['run_dir'] / 'run.json')
    if current != saved['identity']:
        raise ValueError('Code/config/data/source changed; use a new run and init')
    return saved


def initialize(config):
    ident = identity(config)
    directory = ROOT / config['run_dir']
    if directory.exists():
        raise ValueError('Run directory exists; choose a NEW run_dir')
    directory.mkdir(parents=True)
    write_json(directory / 'run.json', {'created_utc': now(), 'identity': ident})
    print('Initialized new Week 5 run; no GPU work performed.')


def pair_path(config, condition, seed):
    if condition not in config['conditions'] or seed not in config['seeds']:
        raise ValueError('Choose a configured condition and seed')
    return ROOT / config['run_dir'] / condition / f'seed_{seed}'


def load_model(run, condition, seed, *, checkpoint=None, trainable=True):
    import run_week3 as acquisition
    acquisition.gpu()
    ident = run['identity']
    source = ident['week4']
    if acquisition.software() != source['source_software']:
        raise ValueError('Software differs from frozen Week 4 baseline; restore pinned Spark environment')
    config = ident['config']
    component = config['conditions'][condition]['component']
    original = ROOT / source['config']['source_run'] / source['adapters'][str(seed)]['path']
    source_run = read_json(ROOT / source['config']['source_run'] / 'run.json')
    model, processor = acquisition.model_for(source_run)
    from peft import PeftModel, LoraConfig, TaskType
    if component == 'language':
        model = PeftModel.from_pretrained(model, checkpoint or original, is_trainable=trainable)
    else:
        targets = vision_targets(model)
        model = PeftModel.from_pretrained(model, original, is_trainable=False)
        if checkpoint:
            model.load_adapter(checkpoint / 'vision', adapter_name='vision', is_trainable=trainable)
        else:
            v = config['vision_lora']
            model.add_adapter('vision', LoraConfig(task_type=TaskType.CAUSAL_LM, r=v['rank'],
                lora_alpha=v['alpha'], lora_dropout=v['dropout'], target_modules=targets, bias='none'))
        # PeftModel.set_adapter is singular. The LoRA tuner supports composition.
        model.base_model.set_adapter(['default', 'vision'])
    names = constrain_trainable(model, component)
    if not trainable:
        model.requires_grad_(False)
    return model, processor, names


def digest_parameters(model, *, frozen=False):
    # Full acquired-adapter digests; sampled sentinels for each frozen base tensor.
    result = {}
    for name, p in model.named_parameters():
        if p.requires_grad == frozen:
            continue
        values = p.detach().reshape(-1)
        if frozen and 'lora_' not in name:
            values = values[::max(1, values.numel() // 1024)][:1024]
        result[name] = hashlib.sha256(values.float().cpu().numpy().tobytes()).hexdigest()
    return result


def save_checkpoint(model, path, component):
    model.save_pretrained(path, safe_serialization=True, selected_adapters=['vision' if component == 'vision' else 'default'])


def checkpoint_hashes(path, component):
    directory = path / 'vision' if component == 'vision' else path
    return {str((directory / n).relative_to(path)): sha256(directory / n) for n in ('adapter_config.json', 'adapter_model.safetensors')}


def baseline(config, seed, split):
    return predictions(ROOT / config['baseline_dir'] / f'seed_{seed}/{split}.jsonl')


def infer(model, processor, records, destination):
    import run_week3 as acquisition
    return acquisition.predict(model, processor, records, destination, 32)


def record_validation(config, model, processor, seed, directory, related_ids):
    result = infer(model, processor, manifest('validation'), directory / 'validation.jsonl')
    before = baseline(config, seed, 'validation')
    write_json(directory / 'paired_validation.json', summarize(before, result, related_ids))
    write_json(directory / 'failure_review.json', failure_review(result, before))
    return result


def set_seed(seed):
    import torch
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_inputs(run, condition):
    ident = run['identity']
    config = ident['config']
    plan = ROOT / ident['week4']['config']['plan_dir']
    forget = load_manifest(plan / config['conditions'][condition]['forget_manifest'], image_root=ROOT, check_images=True)
    retain = load_manifest(plan / 'retain.jsonl', image_root=ROOT, check_images=True)
    if config['conditions'][condition]['retain_modality'] == 'image':
        retain = [r for r in retain if r['image_path']]
    return forget, retain


def training_setup(model, config):
    import torch
    model.config.use_cache = False
    if config['training']['gradient_checkpointing']:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    parameters = [p for p in model.parameters() if p.requires_grad]
    return parameters, torch.optim.AdamW(parameters, lr=config['training']['learning_rate'], weight_decay=0)


def forget_gradient_probe(model, processor, parameters, row):
    """Verify the forgetting path itself, independent of retention gradients."""
    import torch
    from run_week3 import training_batch
    model.train()
    model.zero_grad(set_to_none=True)
    loss = model(**training_batch(processor, row, model.device)).loss
    if loss is None or not loss.requires_grad or not torch.isfinite(loss):
        raise RuntimeError('Forget-only loss has no finite differentiable path')
    (-loss).backward()
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads or any(not torch.isfinite(g).all() for g in grads) or not any(torch.count_nonzero(g).item() for g in grads):
        raise RuntimeError('Forget-only examples have no finite nonzero intended-adapter gradient')
    result = {'example_id': row['example_id'], 'forget_ce': float(loss.detach()),
              'nonzero_gradient_parameters': sum(bool(torch.count_nonzero(g).item()) for g in grads)}
    model.zero_grad(set_to_none=True)
    return result


def update(model, processor, parameters, optimizer, forget, retain, rng, config):
    import torch
    from run_week3 import training_batch
    settings = config['training']
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = {'forget_ce': [], 'retain_ce': []}
    # Separate backward calls avoid retaining two multimodal computation graphs.
    for _ in range(settings['accumulation_pairs']):
        for pool, key, weight in ((forget, 'forget_ce', -1.0), (retain, 'retain_ce', settings['retain_weight'])):
            row = rng.choice(pool)
            batch = training_batch(processor, row, model.device)
            loss = model(**batch).loss
            if loss is None or not loss.requires_grad or not torch.isfinite(loss):
                raise RuntimeError(f'Missing differentiable or finite {key}: {row["example_id"]}')
            losses[key].append(float(loss.detach()))
            (weight * loss / settings['accumulation_pairs']).backward()
            del batch, loss
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads or any(not torch.isfinite(g).all() for g in grads) or not any(torch.count_nonzero(g).item() for g in grads):
        raise RuntimeError('Missing, zero, or non-finite gradients in intended adapter')
    norm = torch.nn.utils.clip_grad_norm_(parameters, settings['max_grad_norm'], error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    result = {k: sum(v) / len(v) for k, v in losses.items()}
    result.update(objective=gradient_difference(result['forget_ce'], result['retain_ce'], settings['retain_weight']),
                  gradient_norm=float(norm), gradients_finite=True)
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
        set_seed(seed)
        model, processor, names = load_model(run, condition, seed)
        parameters, optimizer = training_setup(model, config)
        frozen_before, train_before = digest_parameters(model, frozen=True), digest_parameters(model)
        forget, retain = train_inputs(run, condition)
        probe = forget_gradient_probe(model, processor, parameters, forget[0])
        rng = random.Random(seed)
        from run_week3 import runtime
        logs = []
        for _ in range(config['training']['smoke_steps']):
            log = update(model, processor, parameters, optimizer, forget, retain, rng, config)
            log['runtime'] = runtime()
            logs.append(log)
        if digest_parameters(model, frozen=True) != frozen_before:
            raise RuntimeError('Frozen weights changed during smoke')
        trained = digest_parameters(model)
        if trained == train_before:
            raise RuntimeError('No adapter weights changed')
        component = config['conditions'][condition]['component']
        checkpoint = path / 'checkpoint'
        save_checkpoint(model, checkpoint, component)
        examples = [r for r in manifest('validation') if r['forget']][:5]
        before = infer(model, processor, examples, path / 'before_reload.jsonl')
        del model, processor, optimizer, parameters
        gc.collect(); torch.cuda.empty_cache()
        model, processor, _ = load_model(run, condition, seed, checkpoint=checkpoint)
        if digest_parameters(model) != trained:
            raise RuntimeError('Trainable adapter weights differ after reload')
        after = infer(model, processor, examples, path / 'after_reload.jsonl')
        if [r['prediction'] for r in before] != [r['prediction'] for r in after]:
            raise RuntimeError('Generation differs after reload')
        # Reverify on-disk original adapters and frozen Week 4 records.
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
    smoke_record = read_json(ROOT / config['run_dir'] / 'smoke' / condition / f'seed_{seed}/smoke.json')
    if smoke_record['status'] != 'complete' or smoke_record['identity'] != run['identity']:
        raise ValueError('Complete matching smoke check before training this pair')
    if path.exists():
        raise ValueError('Training output exists; preserve failed seed folder before retrying')
    path.mkdir(parents=True)
    status = {'status': 'running', 'condition': condition, 'seed': seed, 'started_utc': now(), 'steps': 0}
    write_json(path / 'training.json', status)
    import torch
    from run_week3 import runtime
    try:
        set_seed(seed)
        model, processor, names = load_model(run, condition, seed)
        status['trainable_names'] = names
        status['trainable_parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        component = config['conditions'][condition]['component']
        frozen_before = digest_parameters(model, frozen=True)
        related = run['identity']['related_retain_ids']
        zero = path / 'step_0'
        save_checkpoint(model, zero, component)
        initial = record_validation(config, model, processor, seed, zero, related)
        by_id = {r['example_id']: r for r in baseline(config, seed, 'validation')}
        if any(r['prediction'] != by_id[r['example_id']]['prediction'] for r in initial):
            raise RuntimeError('Initial composed model does not reproduce Week 4; diagnose before updates')
        write_json(zero / 'checkpoint.json', {'step': 0, 'adapter_sha256': checkpoint_hashes(zero, component),
                   'validation_sha256': sha256(zero / 'validation.jsonl')})
        parameters, optimizer = training_setup(model, config)
        forget, retain = train_inputs(run, condition)
        status.update(forget_examples=len(forget), retain_examples=len(retain))
        rng = random.Random(seed)
        with (path / 'training_log.jsonl').open('x') as handle:
            for step in range(1, config['training']['steps'] + 1):
                log = update(model, processor, parameters, optimizer, forget, retain, rng, config)
                log.update(step=step, runtime=runtime())
                handle.write(json.dumps(log) + '\n'); handle.flush()
                status['steps'] = step
                print(f'{condition} seed={seed} step={step} forget_ce={log["forget_ce"]:.5f} retain_ce={log["retain_ce"]:.5f}', flush=True)
                if step in config['training']['checkpoints']:
                    if digest_parameters(model, frozen=True) != frozen_before:
                        raise RuntimeError('Frozen base/acquired sentinel changed')
                    checkpoint = path / f'step_{step}'
                    save_checkpoint(model, checkpoint, component)
                    record_validation(config, model, processor, seed, checkpoint, related)
                    write_json(checkpoint / 'checkpoint.json', {'step': step, 'adapter_sha256': checkpoint_hashes(checkpoint, component),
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
    if record['step'] != step or record['adapter_sha256'] != checkpoint_hashes(path, config['conditions'][condition]['component']) or record['validation_sha256'] != sha256(path / 'validation.jsonl'):
        raise ValueError('Checkpoint weights or validation predictions changed')
    verify_prediction_file(path / 'validation.jsonl', manifest('validation'))
    return path, record


def select(config, condition):
    run = checked(config)
    if condition not in config['conditions']:
        raise ValueError('Unknown condition')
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
            candidate['seeds'][str(seed)] = candidate_metrics(baseline(config, seed, 'validation'), predictions(path / 'validation.jsonl'), config['selection'])
        candidates.append(candidate)
    chosen = choose_shared(candidates)
    selected = {'condition': condition, 'step': chosen['step'], 'candidates': candidates,
                'criterion': config['selection'], 'run_sha256': sha256(ROOT / config['run_dir'] / 'run.json'),
                'adapters': {str(seed): verified_checkpoint(config, condition, seed, chosen['step'])[1] for seed in config['seeds']},
                'selected_utc': now(), 'no_measured_forgetting': all(m['newly_incorrect'] == 0 for m in chosen['seeds'].values())}
    write_json(destination, selected)
    print(f'{condition}: shared step {chosen["step"]} selected on validation only')


def evaluate(config, condition, seed):
    run = checked(config)
    pair = pair_path(config, condition, seed)
    # Prevent historical results from entering still-open condition development.
    for name in config['conditions']:
        locked = read_json(ROOT / config['run_dir'] / name / 'selection.json')
        if locked['run_sha256'] != sha256(ROOT / config['run_dir'] / 'run.json'):
            raise ValueError('Lock every condition selection in this run before historical evaluation')
    selection_path = pair.parent / 'selection.json'
    selected = read_json(selection_path)
    if selected['run_sha256'] != sha256(ROOT / config['run_dir'] / 'run.json'):
        raise ValueError('Selection run identity changed')
    checkpoint, record = verified_checkpoint(config, condition, seed, selected['step'])
    if record != selected['adapters'][str(seed)]:
        raise ValueError('Locked selected checkpoint changed')
    destination = pair / 'evaluation'
    if destination.exists():
        raise ValueError('Evaluation output exists; preserve partial folder before retrying unchanged')
    destination.mkdir(parents=True)
    status = {'status': 'running', 'selection_sha256': sha256(selection_path), 'prediction_sha256': {}}
    write_json(destination / 'evaluation.json', status)
    try:
        model, processor, _ = load_model(run, condition, seed, checkpoint=checkpoint, trainable=False)
        for split in ('validation', 'eval', 'robustness'):
            result = infer(model, processor, manifest(split), destination / f'{split}.jsonl')
            if split == 'validation':
                saved = {r['example_id']: r['prediction'] for r in predictions(checkpoint / 'validation.jsonl')}
                if any(r['prediction'] != saved[r['example_id']] for r in result):
                    raise RuntimeError('Selected checkpoint reload does not reproduce its validation answers')
            write_json(destination / f'{split}.paired.json', summarize(baseline(config, seed, split), result, run['identity']['related_retain_ids']))
            write_json(destination / f'{split}.failure_review.json', failure_review(result, baseline(config, seed, split)))
        from run_week3 import predict, runtime
        stations = [r for r in manifest('eval') if r['task'] == 'image_to_location']
        for mode in ('none', 'swapped'):
            predict(model, processor, stations, destination / f'station_{mode}.jsonl', 32, image_mode=mode)
        names = ['validation', 'eval', 'robustness', 'station_none', 'station_swapped']
        status.update(status='complete', prediction_sha256={n: sha256(destination / f'{n}.jsonl') for n in names}, runtime=runtime())
    except Exception as error:
        status.update(status='failed', error=repr(error)); raise
    finally:
        write_json(destination / 'evaluation.json', status)


def report(config):
    run = checked(config)
    directory = ROOT / config['run_dir']
    result = {'scope': 'exploratory_unlearning', 'official_final_gate_verified': False,
              'certified_erasure': False, 'identity': run['identity'], 'conditions': {}}
    lines = ['# Week 5 exploratory gradient-difference pilot', '', 'Historical v3 evaluation; no fresh final-test or certified-erasure claim.', '',
             '| Condition | Seed | Step | Split | Forget attributes lost / baseline correct | Retain overall before → after |',
             '| --- | --- | --- | --- | --- | --- |']
    for condition in config['conditions']:
        selected_path = directory / condition / 'selection.json'
        selected = read_json(selected_path)
        item = {'selection': selected, 'seeds': {}}
        for seed in config['seeds']:
            path = pair_path(config, condition, seed) / 'evaluation'
            done = read_json(path / 'evaluation.json')
            if done['status'] != 'complete' or done['selection_sha256'] != sha256(selected_path):
                raise ValueError('Complete unchanged selected evaluations for every condition/seed')
            _, record = verified_checkpoint(config, condition, seed, selected['step'])
            if record != selected['adapters'][str(seed)]:
                raise ValueError('Selected checkpoint changed')
            splits = {}
            for split in ('validation', 'eval', 'robustness', 'station_none', 'station_swapped'):
                file = path / f'{split}.jsonl'
                if sha256(file) != done['prediction_sha256'][split]:
                    raise ValueError('Selected evaluation predictions changed')
                records = predictions(file)
                if split in ('validation', 'eval', 'robustness'):
                    verify_prediction_file(file, manifest(split))
                summary = summarize(baseline(config, seed, split), records, run['identity']['related_retain_ids'])
                splits[split] = summary
                if split == 'station_swapped':
                    from metrics import exact_match
                    summary['donor_correct'] = sum(exact_match(r['prediction'], r['donor_target']) for r in records)
                if split in ('validation', 'eval', 'robustness'):
                    f = summary['attribute_paired']['group/forget']; retained = summary['paired']['group/retain']
                    lines.append(f'| {condition} | {seed} | {selected["step"]} | {split} | {f["newly_incorrect"]}/{f["baseline_correct"]} | {retained["baseline_correct"]}/{retained["count"]} → {retained["after_correct"]}/{retained["count"]} |')
            item['seeds'][str(seed)] = {'splits': splits, 'training': read_json(pair_path(config, condition, seed) / 'training.json'), 'runtime': done['runtime']}
        result['conditions'][condition] = item
    write_json(directory / 'report.json', result)
    (directory / 'report.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('preflight', 'init', 'smoke', 'train', 'select', 'evaluate', 'report'))
    parser.add_argument('--config', type=Path, default=ROOT / 'week5_robots.yaml')
    parser.add_argument('--condition')
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.stage == 'preflight':
        identity(config); print('Week 5 source, frozen groups, baselines and configuration verified; no GPU work.')
    elif args.stage == 'init':
        initialize(config)
    elif args.stage == 'report':
        report(config)
    elif args.stage == 'select':
        select(config, args.condition)
    else:
        if args.condition not in config['conditions']:
            parser.error('Provide a configured --condition')
        if args.seed is not None and args.seed not in config['seeds']:
            parser.error('Provide seed 422 or 423')
        for seed in ([args.seed] if args.seed is not None else config['seeds']):
            globals()[args.stage](config, args.condition, seed)
            gc.collect()
            import torch
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
