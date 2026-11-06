"""A5 general multimodal utility check on the frozen subset in data/utility_v1/ (500 items).

Stages
  list     CPU: print the models in run order and which are done
  run      GPU: evaluate models (finished ones are skipped; an unfinished folder is moved aside)
  analyze  CPU: outputs/week9/utility/summary.{md,json}

  python scripts/run_utility.py list    --scope full
  python scripts/run_utility.py run     --scope quick          # base, acquired x2, fold 1 strong points (11 models)
  python scripts/run_utility.py run     --scope full           # + folds 2-4 strong points + retain-only controls (51)
  python scripts/run_utility.py analyze

Models: the base model (no adapter); the Week 4 acquired adapters (seeds 422, 423); every Week 8 strong-point
checkpoint (4 conditions x 4 folds x 2 seeds), loaded and hash-verified exactly as Week 8 did; the retain-only
controls at the same steps. Greedy decoding, at most 8 new tokens, using the repo's own predict().
Utility change = paired by item: model correctness minus the acquired model of the same seed; bootstrap over
items (10,000, seed 8). Reads Week 4/7/8 outputs, writes only outputs/week9/utility/.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
import utility as U

OUT = ROOT / 'outputs/week9/utility'
DATA = ROOT / 'data/utility_v1'
FOLDS = (1, 2, 3, 4)
SEEDS = (422, 423)
CONDITIONS = ('language_text', 'language_image', 'language_paired', 'vision_image')
CONTROL_OF = {'control_language_paired': 'language_text', 'control_vision_image': 'vision_image'}


def plan(fold):
    return json.loads((ROOT / f'outputs/week8/confirm_fold{fold}/plan.json').read_text())


def models(scope):
    out = [{'id': 'base', 'kind': 'base'}] + [{'id': f'acquired_s{s}', 'kind': 'acquired', 'seed': s} for s in SEEDS]
    folds = (1,) if scope == 'quick' else FOLDS
    for fold in folds:
        p = plan(fold)
        for c in CONDITIONS:
            step = p['points'][c]['strong']['step']
            out += [{'id': f'f{fold}_{c}_step{step}_s{s}', 'kind': 'unlearned', 'fold': fold, 'condition': c,
                     'step': step, 'seed': s} for s in SEEDS]
    if scope == 'full':
        for fold in FOLDS:
            p = plan(fold)
            for ctl, matched in CONTROL_OF.items():
                step = p['points'][matched]['strong']['step']
                out += [{'id': f'f{fold}_{ctl}_step{step}_s{s}', 'kind': 'control', 'fold': fold, 'condition': ctl,
                         'step': step, 'seed': s} for s in SEEDS]
    return out


def manifest():
    rows = [json.loads(x) for x in (DATA / 'manifest.jsonl').read_text().splitlines() if x.strip()]
    meta = json.loads((DATA / 'meta.json').read_text())
    import hashlib
    if hashlib.sha256((DATA / 'manifest.jsonl').read_bytes()).hexdigest() != meta['manifest_sha256']:
        raise ValueError('data/utility_v1/manifest.jsonl changed since it was frozen')
    return rows


def as_predict_rows(row):
    """run_week3.predict() also writes a robot-benchmark summary that reads task/route/entity_id/forget.
    Fill them with neutral bookkeeping values (in memory only; the frozen manifest is unchanged)."""
    return {**row, 'task': row['benchmark'], 'route': row['benchmark'], 'entity_id': row['category'] or row['benchmark'],
            'forget': False}


def done(m):
    path = OUT / m['id'] / 'status.json'
    return path.is_file() and json.loads(path.read_text()).get('status') == 'complete'


def load(m):
    import yaml
    import run_week8 as R8
    import run_week7 as R7
    import run_week5 as base
    import run_week3 as acquisition
    config = yaml.safe_load((ROOT / f"configs/week8/confirm_fold{m.get('fold', 1)}.yaml").read_text())
    c7, run7 = R8.source(config)                     # verifies the Week 7 run is unchanged
    if m['kind'] == 'base':
        acquisition.gpu()
        source = run7['identity']['week4']
        source_run = acquisition.read_json(ROOT / source['config']['source_run'] / 'run.json')
        model, processor = acquisition.model_for(source_run)
        return model, processor, {'source': 'base model, no adapter'}
    if m['kind'] == 'acquired':
        model, processor, _ = base.load_model(run7, 'language_text', m['seed'], trainable=False)
        return model, processor, {'source': 'week4 acquired adapter'}
    checkpoint, record = R7.verified_checkpoint(c7, m['condition'], m['seed'], m['step'])
    model, processor, _ = base.load_model(run7, m['condition'], m['seed'], checkpoint=checkpoint, trainable=False)
    return model, processor, {'source': R7.rel(checkpoint), 'adapter_sha256': record['adapter_sha256']}


def run_one(m, rows):
    import run_week3 as acquisition
    import torch
    d = OUT / m['id']
    if done(m):
        print(f"skip (complete): {m['id']}")
        return
    if d.exists():
        aside = OUT / 'failed' / f"{m['id']}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        aside.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(d), str(aside))
        print(f'moved unfinished folder to {aside.relative_to(ROOT)}')
    d.mkdir(parents=True)
    status = {**m, 'status': 'running', 'started_utc': datetime.now(timezone.utc).isoformat()}
    (d / 'status.json').write_text(json.dumps(status, indent=1))
    try:
        model, processor, info = load(m)
        acquisition.predict(model, processor, rows, d / 'predictions.jsonl', U.MAX_TOKENS)
        status.update(info, status='complete', runtime=acquisition.runtime(),
                      completed_utc=datetime.now(timezone.utc).isoformat())
        del model
    except Exception as error:
        status.update(status='failed', error=repr(error))
        raise
    finally:
        (d / 'status.json').write_text(json.dumps(status, indent=1))
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    print(f"done: {m['id']}")


def boot(values, n=10000, seed=8):
    import numpy as np
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n, v.size))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def analyze():
    results = {}
    for d in sorted(OUT.iterdir()):
        status = d / 'status.json'
        if d.name == 'failed' or not status.is_file() or json.loads(status.read_text())['status'] != 'complete':
            continue
        m = json.loads(status.read_text())
        rows = [json.loads(x) for x in (d / 'predictions.jsonl').read_text().splitlines() if x.strip()]
        results[m['id']] = (m, {r['example_id']: r for r in rows})
    if not results:
        raise SystemExit('No completed utility runs yet')
    benches = ('pope', 'scienceqa')
    lines = ['# A5 general multimodal utility (exploratory)', '', '```text', __doc__.split('Models:')[1].strip(), '```', '',
             '## Per model', '', '| model | POPE acc | POPE F1 | POPE yes-rate | POPE invalid | ScienceQA acc | ScienceQA invalid |',
             '|---|---|---|---|---|---|---|']
    summary = {'models': {}, 'groups': {}}
    for mid, (m, by) in results.items():
        s = {b: U.summarize([r for r in by.values() if r['benchmark'] == b]) for b in benches}
        summary['models'][mid] = s
        p, q = s['pope'], s['scienceqa']
        lines.append(f"| {mid} | {100*p['accuracy']:.1f} | {100*p['f1']:.1f} | {100*p['yes_rate']:.1f} | "
                     f"{100*p['invalid']:.1f} | {100*q['accuracy']:.1f} | {100*q['invalid']:.1f} |")
    groups = {}
    for mid, (m, by) in results.items():
        if m['kind'] in ('unlearned', 'control'):
            groups.setdefault(m['condition'], []).append((m, by))
    lines += ['', '## Change vs the acquired model (paired by item, same seed; mean over folds and seeds)', '',
              '| group | models | POPE acc change (pts) [95% CI] | ScienceQA acc change (pts) [95% CI] |', '|---|---|---|---|']
    acq = {results[f'acquired_s{s}'][0]['seed']: results[f'acquired_s{s}'][1] for s in SEEDS if f'acquired_s{s}' in results}
    if 'base' in results:
        groups = {'base (no adapter)': [({'seed': s}, results['base'][1]) for s in acq], **groups}
    for g, members in groups.items():
        members = [(m, by) for m, by in members if m['seed'] in acq]
        cells = []
        for b in benches:
            ids = [i for i, r in acq[SEEDS[0]].items() if r['benchmark'] == b] if acq else []
            diffs = [sum(U.score(by[i])[1] - U.score(acq[m['seed']][i])[1] for m, by in members) / len(members)
                     for i in ids] if members else []
            if diffs:
                mean, lo, hi = boot(diffs)
                summary['groups'].setdefault(g, {})[b] = {'mean': mean, 'ci95': [lo, hi], 'models': len(members)}
                cells.append(f'{100*mean:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]')
            else:
                cells.append('n/a')
        lines.append(f'| {g} | {len(members)} | ' + ' | '.join(cells) + ' |')
    lines += ['', 'Exploratory: chosen after the confirmatory results were seen; subset frozen in data/utility_v1/meta.json.']
    (OUT / 'summary.md').write_text('\n'.join(lines) + '\n')
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(f'Wrote {OUT / "summary.md"} ({len(results)} models)')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=('list', 'run', 'analyze'))
    parser.add_argument('--scope', choices=('quick', 'full'), default='full')
    parser.add_argument('--only', help='run one model id (see list)')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == 'analyze':
        return analyze()
    todo = models(args.scope)
    if args.only:
        todo = [m for m in todo if m['id'] == args.only] or parser.error('unknown model id')
    if args.stage == 'list':
        for m in todo:
            print(f"{'done   ' if done(m) else 'pending'}  {m['id']}")
        print(f'{len(todo)} models, {sum(map(done, todo))} done')
        return
    rows = [as_predict_rows(r) for r in manifest()]
    for m in todo:
        run_one(m, rows)


if __name__ == '__main__':
    main()
