"""Demo only: regenerate per-step relearning adapters for one confirmatory fold and seed.

Week 8 kept only each arm's final adapter. The demo app needs the adapter at every measured step so it can
run the real model live at step 0, 1, 2, 4, 8, 16, 32. This script replays the frozen Week 8 relearning loop
(same plan.json, same batch schedule, same seed, same optimizer settings) and saves the language adapter at
each step. It then answers the forget robots' eval questions and compares them with the answers Week 8
recorded at that step, so you can see that the checkpoints reproduce the real run.

Run on the DGX Spark, inside the pinned container (it refuses to run anywhere else):

    source /tmp/robots-env/bin/activate
    export CUDA_VISIBLE_DEVICES=0 HF_HOME=/hf-cache USER=robots LOGNAME=robots
    export TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_1006 && mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
    python demo/make_relearn_checkpoints.py            # fold 3, seed 423, 5 arms, steps up to 32

Reads Week 3-8 code and outputs; never writes to them. Output: outputs/demo/relearn_fold<F>/<arm>/seed_<S>/.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
import yaml
import run_week8 as R8
import run_week7 as R7
import run_week5 as base
import week8 as W

DEFAULT_ARMS = [
    'unlearned__language_text__strong__relearn_image',   # forgot via text, relearn via image, watch text
    'unrelated__language_text__strong__relearn_image',   # same start, relearn OTHER robots (generic repair)
    'scratch__relearn_image',                             # never knew the facts, learn via image, watch text
    'unlearned__vision_image__strong__relearn_text',     # forgot via vision adapter, relearn via text, watch image
    'scratch__relearn_text',
]


def recorded(run_dir, arm, seed, step):
    path = ROOT / run_dir / 'arms' / arm / f'seed_{seed}' / f'step_{step}' / 'eval.jsonl'
    return {r['example_id']: r['prediction'] for r in map(json.loads, path.read_text().splitlines()) if r}


def save_and_check(model, processor, rows, run_dir, arm, seed, step, out):
    folder = out / f'step_{step}'
    folder.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(folder, safe_serialization=True, selected_adapters=['default'])
    got = base.infer(model, processor, rows, folder / 'forget_eval.jsonl')
    ref = recorded(run_dir, arm, seed, step)
    same = sum(r['prediction'] == ref.get(r['example_id']) for r in got)
    diffs = [{'id': r['example_id'], 'now': r['prediction'], 'week8': ref.get(r['example_id'])}
             for r in got if r['prediction'] != ref.get(r['example_id'])]
    check = {'step': step, 'questions': len(got), 'match_week8': same, 'differences': diffs}
    (folder / 'reproduction_check.json').write_text(json.dumps(check, indent=2))
    print(f'  step {step:>2}: saved adapter, {same}/{len(got)} answers match Week 8', flush=True)
    return check


def run_arm(config, plan, arm, seed, max_step, out_root):
    out = out_root / arm['id'] / f'seed_{seed}'
    if (out / 'done.json').is_file():
        print(f'skip (done): {arm["id"]}')
        return
    if out.exists():
        sys.exit(f'{out.relative_to(ROOT)} exists but is incomplete. Rename it and rerun.')
    out.mkdir(parents=True)
    c7, _ = R8.source(config)
    r = config['relearn']
    base.set_seed(seed)
    model, processor, names, info = R8.load_for_arm(config, arm, seed)
    info.pop('reference')
    forget = set(plan['forget_entity_ids'])
    eval_rows = [row for row in R7.fold_manifest(c7, 'eval') if row['entity_id'] in forget]
    key = R8.set_key(arm)
    wanted = set(plan['relearn_sets'][key])
    folder = 'retain' if arm['kind'] == 'unrelated' else f"{arm['relearn_route']}_forget"
    rows = {row['example_id']: row for row in R8.fold_rows(folder, config['fold']) if row['example_id'] in wanted}
    if set(rows) != wanted:
        raise ValueError('Relearning rows differ from plan.json')
    print(f'{arm["id"]} seed {seed}: {len(rows)} relearning examples, start = {info["source_checkpoint"]}', flush=True)
    checks = [save_and_check(model, processor, eval_rows, config['run_dir'], arm['id'], seed, 0, out)]
    shim = {'training': {'gradient_checkpointing': r['gradient_checkpointing'], 'learning_rate': r['learning_rate']}}
    parameters, optimizer = base.training_setup(model, shim)
    batches = plan['schedules'][str(seed)][key]
    log = []
    for step in range(1, max_step + 1):
        entry = R8.update(model, processor, parameters, optimizer, [rows[i] for i in batches[step - 1]], r['max_grad_norm'])
        log.append({**entry, 'step': step})
        if step in r['steps']:
            checks.append(save_and_check(model, processor, eval_rows, config['run_dir'], arm['id'], seed, step, out))
    (out / 'training_log.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in log))
    (out / 'done.json').write_text(json.dumps({
        'arm': arm, 'seed': seed, 'fold': config['fold'], 'source': info, 'steps_saved': [c['step'] for c in checks],
        'all_answers_match_week8': all(c['match_week8'] == c['questions'] for c in checks),
        'relearning_examples': sorted(rows)}, indent=2))
    del model, optimizer
    R8.release_gpu()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--fold', type=int, default=3)
    p.add_argument('--seed', type=int, default=423)
    p.add_argument('--max-step', type=int, default=32)
    p.add_argument('--arms', nargs='*', default=DEFAULT_ARMS)
    args = p.parse_args()
    config_path = ROOT / f'configs/week8/confirm_fold{args.fold}.yaml'
    config = yaml.safe_load(config_path.read_text())
    W.validate_config(config)
    W.frozen_guard(config, config_path, ROOT, R8.code_hashes())
    plan = R8.checked(config)
    if args.max_step not in config['relearn']['steps']:
        p.error(f'--max-step must be one of {config["relearn"]["steps"]}')
    arms = {a['id']: a for a in plan['arms']}
    missing = [a for a in args.arms if a not in arms]
    if missing:
        p.error(f'Not in fold {args.fold} plan: {missing}')
    out_root = ROOT / f'outputs/demo/relearn_fold{args.fold}'
    for arm_id in args.arms:
        run_arm(config, plan, arms[arm_id], args.seed, args.max_step, out_root)
    print(f'Done. Checkpoints in {out_root.relative_to(ROOT)}. Copy that folder to the Mac repo at the same path.')


if __name__ == '__main__':
    main()
