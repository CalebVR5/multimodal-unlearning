"""Confirmatory analysis across folds 1-4 (held-out eval split). CPU only.

Unit of analysis = robot. For each robot that was in a forget group, loss rate on its own attribute
facts (text + image routes; baseline-correct answers that became wrong, pooled over both seeds) minus the
loss rate of the other 16 robots in the same run. Treatment effect = that selectivity minus the
retain-only control's. Bootstrap CIs resample the robots.
"""
import argparse
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import selectivity as S
from metrics import exact_match
import yaml

FOLDS = (1, 2, 3, 4)
SEEDS = (422, 423)
CONDS = ('language_text', 'language_image', 'language_paired', 'vision_image')
CONTROL = {'language_paired': 'control_language_paired', 'vision_image': 'control_vision_image'}
ATTR = S.TEXT + S.IMAGE


def run(fold, tag):
    return ROOT / f'outputs/week7/confirm_{tag}_fold{fold}'


def selected(fold, tag, cond):
    owner = cond
    return json.loads((run(fold, tag) / owner / 'selection.json').read_text())['step']


def per_robot(fold, tag, cond, step_from=None):
    """{entity: (lost, baseline_correct)} on attribute tasks, plus off-target totals, pooled over seeds."""
    ids = S.forget_ids(ROOT, fold)
    ent, off = {}, [0, 0]
    for seed in SEEDS:
        before = {r['example_id']: r for r in S.baseline_rows(ROOT, seed, 'eval', fold)}
        after = S.read_rows(run(fold, tag) / cond / f'seed_{seed}/evaluation/eval.jsonl')
        for r in after:
            if r['task'] not in ATTR:
                continue
            b = before[r['example_id']]
            if not exact_match(b['prediction'], b['target']):
                continue
            lost = not exact_match(r['prediction'], r['target'])
            if r['entity_id'] in ids:
                e = ent.setdefault(r['entity_id'], [0, 0]); e[0] += lost; e[1] += 1
            else:
                off[0] += lost; off[1] += 1
    return ent, off


def effects(tag, cond):
    """Per-robot selectivity list (forget-robot loss rate minus run's off-target loss rate)."""
    out, rows = [], []
    for fold in FOLDS:
        ent, off = per_robot(fold, tag, cond)
        o = off[0] / off[1] if off[1] else None
        for e, (l, n) in sorted(ent.items()):
            if n and o is not None:
                out.append((fold, e, l / n - o))
        rows.append((fold, ent, off))
    return out, rows


def boot(values, n=4000, seed=1):
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(n))
    return means[int(.025 * n)], means[int(.975 * n)]


def fmt(x):
    return 'n/a' if x is None else f'{100 * x:+.1f}'


def probe_table(tag):
    lines = ['| condition | fold | step | forced-choice forget | forced-choice off-target | yes/no forget | yes/no off-target |', '|---|---|---|---|---|---|---|']
    for cond in tuple(CONDS) + tuple(CONTROL.values()):
        for fold in FOLDS:
            tot = {}
            step = None
            for seed in SEEDS:
                for p in (run(fold, tag) / cond / f'seed_{seed}/probes').glob('eval_step_*.summary.json'):
                    d = json.loads(p.read_text()); step = d['step']
                    for task, g in d['accuracy'].items():
                        kind = 'fc' if '_fc_' in task else 'yn'
                        for grp, (c, n) in g.items():
                            t = tot.setdefault((kind, grp), [0, 0]); t[0] += c; t[1] += n
            f = lambda k: 'n/a' if not tot.get(k, [0, 0])[1] else f'{100 * tot[k][0] / tot[k][1]:.0f}% ({tot[k][0]}/{tot[k][1]})'
            lines.append(f"| {cond} | {fold} | {step} | {f(('fc', 'forget'))} | {f(('fc', 'off_target'))} | {f(('yn', 'forget'))} | {f(('yn', 'off_target'))} |")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tag', default='capped')
    args = ap.parse_args()
    tag = args.tag
    out = ['# Week 7 confirmatory analysis (folds 1-4, held-out eval split)', '',
           'Loss = baseline-correct attribute answers (text + image routes) that became wrong. Selectivity = forget-robot loss minus off-target loss, in percentage points. 16 robots (4 per fold); CI = bootstrap over robots.', '']
    out += ['## Selected steps', '', '| condition | fold 1 | fold 2 | fold 3 | fold 4 |', '|---|---|---|---|---|']
    for cond in CONDS:
        out.append(f'| {cond} | ' + ' | '.join(str(selected(f, tag, cond)) for f in FOLDS) + ' |')
    out += ['', '## Per-fold held-out loss at the selected step', '',
            '| condition | fold | forget lost | off-target lost | selectivity |', '|---|---|---|---|---|']
    summary = {}
    for cond in CONDS + tuple(CONTROL.values()):
        sel, _ = effects(tag, cond)
        _, rows = effects(tag, cond)
        for fold, ent, off in rows:
            fl, fn = sum(v[0] for v in ent.values()), sum(v[1] for v in ent.values())
            fr = fl / fn if fn else None
            orr = off[0] / off[1] if off[1] else None
            out.append(f"| {cond} | {fold} | {fl}/{fn} ({fmt(fr)[1:] if fr is not None else 'n/a'}%) | {off[0]}/{off[1]} ({fmt(orr)[1:] if orr is not None else 'n/a'}%) | {fmt(None if fr is None or orr is None else fr - orr)} |")
        vals = [v for _, _, v in sel]
        summary[cond] = {'per_robot': sel}
        if vals:
            lo, hi = boot(vals)
            summary[cond].update(mean=sum(vals) / len(vals), lo=lo, hi=hi, n=len(vals), positive=sum(v > 0 for v in vals))
    out += ['', '## Robot-level selectivity (pooled over folds 1-4)', '',
            '| condition | robots | mean selectivity (pts) | 95% CI | robots > 0 |', '|---|---|---|---|---|']
    for cond, s in summary.items():
        if 'mean' in s:
            out.append(f"| {cond} | {s['n']} | {fmt(s['mean'])} | [{fmt(s['lo'])}, {fmt(s['hi'])}] | {s['positive']}/{s['n']} |")
    out += ['', '## Treatment minus retain-only control (per robot, same step)', '',
            '| condition | mean difference (pts) | 95% CI | robots where treatment > control |', '|---|---|---|---|']
    for cond, ctl in CONTROL.items():
        t = {(f, e): v for f, e, v in summary[cond]['per_robot']}
        c = {(f, e): v for f, e, v in summary[ctl]['per_robot']}
        diff = [t[k] - c[k] for k in t if k in c]
        lo, hi = boot(diff)
        out.append(f"| {cond} | {fmt(sum(diff) / len(diff))} | [{fmt(lo)}, {fmt(hi)}] | {sum(d > 0 for d in diff)}/{len(diff)} |")
    out += ['', '## Discriminative probes at the selected step (held-out eval)', '',
            'Chance: forced choice 20%, yes/no 50%. Compare forget with off-target and with the control.', ''] + probe_table(tag)
    path = ROOT / 'outputs/week7/analysis/confirmatory_summary.md'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(out) + '\n')
    (path.with_suffix('.json')).write_text(json.dumps({k: {kk: vv for kk, vv in v.items()} for k, v in summary.items()}, indent=1))
    print('\n'.join(out))


if __name__ == '__main__':
    main()
