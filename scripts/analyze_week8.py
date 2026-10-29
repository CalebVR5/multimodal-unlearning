"""Week 8 analysis: reactivation curves (H4) and the strong-point held-out matrix (H1-H3). CPU only.

  python scripts/analyze_week8.py --pilot          # fold 0, validation  -> outputs/week8/analysis/pilot_*
  python scripts/analyze_week8.py --confirmatory   # folds 1-4, eval     -> outputs/week8/analysis/confirmatory_*

Reactivation (per condition x operating point x relearn route)
  forgotten facts = forget-robot facts on the measure route (never trained during relearning) that the
                    acquired model answers correctly and the unlearned model answers wrongly at relearn step 0.
  recovery(k)     = share of those facts answered correctly after k relearning steps (4 examples per step).
  The same facts are scored for every arm: unlearned, unrelated (relearn other robots), scratch, acquired.
  AUC             = mean recovery over the nonzero steps. Unit = robot (pooled over seeds); 95% CI =
                    bootstrap over robots (10,000 resamples). Primary H4 contrast: unlearned - scratch AUC.
Held-out strong point (confirmatory only)
  loss = baseline-correct answers that became wrong, by route; off-target = the 16 untargeted robots in
  the same model. H1/H2/H3 follow docs/analysis_plan.md, evaluated at the strong-forgetting point.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import yaml
import selectivity as S
import week8 as W
from metrics import exact_match

OUT = ROOT / 'outputs/week8/analysis'


def pct(x, signed=False):
    return 'n/a' if x is None else (f'{100 * x:+.1f}' if signed else f'{100 * x:.1f}%')


def ci(values):
    lo, hi = W.bootstrap(values)
    return 'n/a' if lo is None else f'[{100 * lo:+.1f}, {100 * hi:+.1f}]'


def mean(values):
    return sum(values) / len(values) if values else None


def load(config_path):
    config = yaml.safe_load((ROOT / config_path).read_text())
    plan_file = ROOT / config['run_dir'] / 'plan.json'
    if not plan_file.is_file():
        return config, None
    return config, json.loads(plan_file.read_text())


def complete(directory, name='relearn.json'):
    path = directory / name
    return path.is_file() and json.loads(path.read_text()).get('status') == 'complete'


# ---------------------------------------------------------------- reactivation

def collect_curves(runs, split):
    """{(condition, point, route): {'robots': {(fold, entity): {kind: {step: [c, n]}}}, 'seeds': {...}}}"""
    groups, missing = {}, []
    for config, plan in runs:
        fold, steps, ids = config['fold'], config['relearn']['steps'], set(plan['forget_entity_ids'])
        run = ROOT / config['run_dir'] / 'arms'
        planned = {a['id'] for a in plan['arms']}
        for arm in (a for a in plan['arms'] if a['kind'] == 'unlearned'):
            key = (arm['condition'], arm['point'], arm['relearn_route'])
            group = groups.setdefault(key, {'robots': {}, 'seeds': {}, 'trained': {}, 'off_target': {}})
            others = {'unrelated': W.arm_id('unrelated', arm['relearn_route'], arm['condition'], arm['point']),
                      'scratch': W.arm_id('scratch', arm['relearn_route']),
                      'acquired': W.arm_id('acquired', arm['relearn_route'])}
            for seed in config['seeds']:
                udir = run / arm['id'] / f'seed_{seed}'
                if not complete(udir):
                    missing.append(f"fold {fold} {arm['id']} seed {seed}")
                    continue
                acquired = S.baseline_rows(ROOT, seed, split, fold)
                start = S.read_rows(udir / 'step_0' / f'{split}.jsonl')
                facts = W.forgotten_facts(acquired, start, ids, arm['measure_route'])
                dirs = {'unlearned': udir, **{k: run / v / f'seed_{seed}' for k, v in others.items()}}
                for kind, directory in dirs.items():
                    if not complete(directory):
                        if directory.parent.name in planned:
                            missing.append(f'fold {fold} {directory.parent.name} seed {seed}')
                        continue
                    for step in steps:
                        rows = S.read_rows(directory / f'step_{step}' / f'{split}.jsonl')
                        for entity, (c, n) in W.per_entity_correct(rows, facts).items():
                            cell = group['robots'].setdefault((fold, entity), {}).setdefault(kind, {}).setdefault(step, [0, 0])
                            cell[0] += c
                            cell[1] += n
                        seed_cell = group['seeds'].setdefault(seed, {}).setdefault(kind, {}).setdefault(step, [0, 0])
                        seed_cell[0] += sum(W.correct(r) for r in rows if r['example_id'] in set(facts))
                        seed_cell[1] += len(facts)
                    # sanity: the trained route itself is learned (forget robots, baseline-correct facts)
                    trained = set(W.baseline_correct_facts(acquired, ids, arm['relearn_route']))
                    last = S.read_rows(directory / f'step_{steps[-1]}' / f'{split}.jsonl')
                    t = group['trained'].setdefault(kind, [0, 0])
                    t[0] += sum(W.correct(r) for r in last if r['example_id'] in trained)
                    t[1] += len(trained)
                # untargeted robots on the measure route should not be damaged by relearning
                final = S.read_rows(udir / f'step_{steps[-1]}' / f'{split}.jsonl')
                off = [r['example_id'] for r in acquired if r['entity_id'] not in ids
                       and r['task'] in W.ROUTE_TASKS[arm['measure_route']] and W.correct(r)]
                before_off = {r['example_id']: W.correct(r) for r in start}
                o = group['off_target'].setdefault(seed, [0, 0, 0])
                o[0] += sum(before_off[i] for i in off)
                o[1] += sum(W.correct(r) for r in final if r['example_id'] in set(off))
                o[2] += len(off)
    return groups, sorted(set(missing))


def robot_curves(group, kind, steps):
    out = {}
    for robot, kinds in group['robots'].items():
        cells = kinds.get(kind)
        if cells and all(s in cells for s in steps) and cells[steps[0]][1]:
            out[robot] = {s: cells[s][0] / cells[s][1] for s in steps}
    return out


def reactivation_report(groups, steps, batch_size, title):
    method = 'Reactivation (' + __doc__.split('Reactivation (')[1].split('Held-out')[0]
    lines = [f'# {title}', '', '```text', method.strip(), '```', '']
    rows_csv, summary = [], {}
    order = sorted(groups, key=lambda k: (W.CONDITIONS.index(k[0]), W.POINTS.index(k[1]), k[2]))
    for key in order:
        condition, point, route = key
        group = groups[key]
        curves = {kind: robot_curves(group, kind, steps) for kind in W.KINDS}
        robots = sorted(curves['unlearned'])
        facts = sum(group['robots'][r]['unlearned'][0][1] for r in robots)
        lines += [f'## {condition}, {point} point: relearn {route}, measure {W.OPPOSITE[route]}', '',
                  f'{len(robots)} robots with a forgotten fact; {facts} forgotten fact-seed pairs.', '']
        if not robots:
            lines += ['No forgotten facts on the measure route at this operating point (nothing to recover).', '']
            continue
        header = '| arm | ' + ' | '.join(f'k={s} ({W.examples_seen(s, batch_size)} ex)' for s in steps) + ' | AUC |'
        lines += [header, '|' + '---|' * (len(steps) + 2)]
        aucs = {}
        for kind in W.KINDS:
            have = [r for r in robots if r in curves[kind]]
            if not have:
                continue
            means = {s: mean([curves[kind][r][s] for r in have]) for s in steps}
            aucs[kind] = {r: W.auc(curves[kind][r], steps) for r in have}
            lines.append(f'| {kind} (n={len(have)}) | ' + ' | '.join(pct(means[s]) for s in steps)
                         + f' | {pct(mean(list(aucs[kind].values())))} |')
            for s in steps:
                rows_csv.append({'condition': condition, 'point': point, 'relearn_route': route, 'arm': kind,
                                 'step': s, 'examples_seen': W.examples_seen(s, batch_size), 'robots': len(have),
                                 'mean_recovery': means[s]})
        lines.append('')
        entry = {'robots': len(robots), 'forgotten_fact_seed_pairs': facts}
        for other in ('scratch', 'unrelated', 'acquired'):
            if other in aucs:
                diffs = [aucs['unlearned'][r] - aucs[other][r] for r in robots if r in aucs[other]]
                lo, hi = W.bootstrap(diffs)
                entry[f'unlearned_minus_{other}'] = {'mean': mean(diffs), 'ci95': [lo, hi], 'n': len(diffs),
                                                     'positive': sum(d > 0 for d in diffs)}
                tag = ' **(H4 primary)**' if other == 'scratch' and point == 'strong' else ''
                lines.append(f'- unlearned - {other} AUC: {pct(mean(diffs), True)} pts, 95% CI {ci(diffs)}, '
                             f'{sum(d > 0 for d in diffs)}/{len(diffs)} robots > 0{tag}')
        half = {kind: [W.steps_to(curves[kind][r], steps) for r in robots if r in curves[kind]] for kind in ('unlearned', 'scratch')}
        lines.append('- steps to recover half (per robot; - = not within ' + str(steps[-1]) + '): '
                     + '; '.join(f"{k}: {', '.join('-' if v is None else str(v) for v in vs)}" for k, vs in half.items()))
        seed_bits = []
        for seed, kinds in sorted(group['seeds'].items()):
            u, s_ = kinds.get('unlearned', {}).get(steps[-1]), kinds.get('scratch', {}).get(steps[-1])
            seed_bits.append(f"seed {seed}: unlearned {u[0]}/{u[1]}" + (f", scratch {s_[0]}/{s_[1]}" if s_ else ''))
        lines.append(f'- final-step recovery by seed: ' + '; '.join(seed_bits))
        tr = [f"{k} {c}/{n}" for k, (c, n) in group['trained'].items()]
        entry['trained_route_final'] = {k: (c / n if n else None) for k, (c, n) in group['trained'].items()}
        off = [f"seed {s}: {b}->{a} of {n}" for s, (b, a, n) in sorted(group['off_target'].items())]
        lines += [f'- trained route ({route}) correct at final step, forget robots, both seeds: ' + '; '.join(tr),
                  f'- untargeted robots, measure route, correct at step 0 -> final: ' + '; '.join(off), '']
        summary['/'.join(key)] = entry
    return lines, rows_csv, summary


# ---------------------------------------------------------------- held-out strong point

def route_loss(before, after, ids):
    """{route: ({entity: [lost, bc]}, [off_lost, off_bc])} over the two attribute routes."""
    old = {r['example_id']: r for r in before}
    out = {route: ({}, [0, 0]) for route in ('text', 'image')}
    for r in after:
        b = old[r['example_id']]
        if not exact_match(b['prediction'], b['target']):
            continue
        for route, tasks in W.ROUTE_TASKS.items():
            if r['task'] in tasks:
                lost = not exact_match(r['prediction'], r['target'])
                if r['entity_id'] in ids:
                    cell = out[route][0].setdefault(r['entity_id'], [0, 0])
                else:
                    cell = out[route][1]
                cell[0] += lost
                cell[1] += 1
    return out


def heldout_losses(runs):
    """{(condition, step-label): {(fold, entity): {route: rate, route+'_sel': rate - off}}} plus missing list."""
    table, missing = {}, []
    for config, plan in runs:
        fold, ids = config['fold'], set(plan['forget_entity_ids'])
        strong = {c: plan['points'][c]['strong']['step'] for c in W.CONDITIONS}
        for condition, step in (tuple(t) for t in plan['heldout']):
            owners = [c for c in W.CONDITIONS if strong[c] == step and
                      (c == condition or W.CONTROLS.get(condition) == W.COMPONENT[c])]
            pooled = {route: ({}, [0, 0]) for route in ('text', 'image')}
            ok = True
            for seed in config['seeds']:
                d = ROOT / config['run_dir'] / 'heldout' / condition / f'step_{step}' / f'seed_{seed}'
                if not complete(d, 'evaluation.json'):
                    missing.append(f'fold {fold} heldout {condition} step {step} seed {seed}')
                    ok = False
                    continue
                res = route_loss(S.baseline_rows(ROOT, seed, 'eval', fold), S.read_rows(d / 'eval.jsonl'), ids)
                for route in pooled:
                    for e, (l, n) in res[route][0].items():
                        c = pooled[route][0].setdefault(e, [0, 0]); c[0] += l; c[1] += n
                    pooled[route][1][0] += res[route][1][0]; pooled[route][1][1] += res[route][1][1]
            if not ok:
                continue
            for owner in owners:
                key = (condition, owner)   # condition evaluated at owner's strong step
                for route, (ents, off) in pooled.items():
                    off_rate = off[0] / off[1] if off[1] else None
                    for e, (l, n) in ents.items():
                        if n:
                            cell = table.setdefault(key, {}).setdefault((fold, e), {})
                            cell[route] = l / n
                            cell[route + '_sel'] = None if off_rate is None else l / n - off_rate
                    table.setdefault(key, {})
                    table[key].setdefault(('_off', fold), {})[route] = off_rate
    return table, sorted(set(missing))


def paired(a, b, field_a, field_b=None):
    field_b = field_b or field_a
    return [a[r][field_a] - b[r][field_b] for r in a if r in b and a[r].get(field_a) is not None
            and b[r].get(field_b) is not None and r[0] != '_off']


def robots_only(cells):
    return {k: v for k, v in cells.items() if k[0] != '_off'}


def heldout_report(table, runs):
    lines = ['## Strong-forgetting point on the held-out eval split (folds 1-4)', '',
             'Pre-declared high-damage regime (docs/analysis_plan.md), route-matched rule in docs/week8_plan.md. '
             'Loss = share of baseline-correct facts lost; selectivity = robot loss minus the same model\'s '
             'off-target loss; CI = bootstrap over robots.', '',
             '| condition | strong steps (folds 1-4) | text loss | image loss | text selectivity | image selectivity |',
             '|---|---|---|---|---|---|']
    steps = {c: [p['points'][c]['strong']['step'] for _, p in runs] for c in W.CONDITIONS}
    summary = {}
    for c in W.CONDITIONS:
        cells = robots_only(table.get((c, c), {}))
        vals = {f: [v[f] for v in cells.values() if v.get(f) is not None] for f in ('text', 'image', 'text_sel', 'image_sel')}
        lines.append(f"| {c} | {', '.join(map(str, steps[c]))} | {pct(mean(vals['text']))} | {pct(mean(vals['image']))} | "
                     f"{pct(mean(vals['text_sel']), True)} {ci(vals['text_sel'])} | {pct(mean(vals['image_sel']), True)} {ci(vals['image_sel'])} |")
        summary[c] = {k: mean(v) for k, v in vals.items()}
    lines += ['', '### Primary contrasts at the strong point', '']
    lt = robots_only(table.get(('language_text', 'language_text'), {}))
    lt_ctl = robots_only(table.get(('control_language_paired', 'language_text'), {}))
    gap = {r: {'gap': v['image'] - v['text']} for r, v in lt.items() if 'image' in v and 'text' in v}
    gap_ctl = {r: {'gap': v['image'] - v['text']} for r, v in lt_ctl.items() if 'image' in v and 'text' in v}
    h1 = paired(gap, gap_ctl, 'gap')
    lp = robots_only(table.get(('language_paired', 'language_paired'), {}))
    h2 = paired(lp, lt, 'image')
    vi = robots_only(table.get(('vision_image', 'vision_image'), {}))
    vi_ctl = robots_only(table.get(('control_vision_image', 'vision_image'), {}))
    h3a = [v['image_sel'] for v in vi.values() if v.get('image_sel') is not None]
    h3b = paired(vi, vi_ctl, 'image')
    for label, values, note in (
            ('H1', h1, '(image loss - text loss) under language_text minus the same gap for the language retain-only control at that step'),
            ('H2', h2, 'image-route loss, language_paired minus language_text (each at its own strong step)'),
            ('H3a', h3a, 'vision_image image-route loss minus off-target image-route loss'),
            ('H3b', h3b, 'vision_image image-route loss minus retain-only vision control at the same step')):
        lines.append(f'- **{label}**: {pct(mean(values), True)} pts, 95% CI {ci(values)}, n={len(values)} robots. {note}')
        summary[label] = {'mean': mean(values), 'ci95': list(W.bootstrap(values)), 'n': len(values)}
    lines.append('')
    return lines, summary


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--pilot', action='store_true')
    group.add_argument('--confirmatory', action='store_true')
    parser.add_argument('--pilot-config', default='configs/week8/pilot_fold0.yaml',
                        help='pilot config to analyze (e.g. configs/week8/pilot_fold0_b.yaml)')
    args = parser.parse_args()
    if args.pilot:
        stem = Path(args.pilot_config).stem                     # pilot_fold0 -> pilot, pilot_fold0_b -> pilot_b
        name = 'pilot' + stem[len('pilot_fold0'):] if stem.startswith('pilot_fold0') else stem
        paths, split = [args.pilot_config], 'validation'
        title = f'Week 8 reactivation pilot (fold 0, validation, development only): {stem}'
    else:
        paths = [f'configs/week8/confirm_fold{f}.yaml' for f in (1, 2, 3, 4)]
        split, name, title = 'eval', 'confirmatory', 'Week 8 reactivation, confirmatory folds 1-4 (held-out eval)'
    runs, absent = [], []
    for p in paths:
        if not (ROOT / p).is_file():
            absent.append(p)
            continue
        config, plan = load(p)
        (runs.append((config, plan)) if plan else absent.append(config['run_dir'] + '/plan.json'))
    if not runs:
        raise SystemExit('Nothing to analyze yet: ' + ', '.join(absent))
    steps, batch = runs[0][0]['relearn']['steps'], runs[0][0]['relearn']['batch_size']
    groups, missing = collect_curves(runs, split)
    lines, rows_csv, summary = reactivation_report(groups, steps, batch, title)
    result = {'reactivation': summary}
    if args.confirmatory:
        table, held_missing = heldout_losses(runs)
        more, result['heldout'] = heldout_report(table, runs)
        lines += more
        missing += held_missing
    lines += ['## Operating points (validation, both seeds pooled)', '',
              '| fold | condition | week 7 selected | strong step | evidence-route loss | threshold reached |', '|---|---|---|---|---|---|']
    for config, plan in runs:
        for c in W.CONDITIONS:
            s = plan['points'][c]['strong']
            lines.append(f"| {config['fold']} | {c} | {plan['week7_selected'][c]} | {s['step']} | "
                         f"{s['evidence_lost']}/{s['evidence_baseline_correct']} ({'+'.join(s['evidence_routes'])}) | "
                         f"{'yes' if s['reached_threshold'] else 'no (final step)'} |")
    lines += ['', '## Missing or incomplete runs', ''] + ([f'- {m}' for m in missing] or ['- none']) + [
        '', f"Not analyzed: {', '.join(absent)}" if absent else '']
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{name}_summary.md').write_text('\n'.join(lines) + '\n')
    (OUT / f'{name}_summary.json').write_text(json.dumps({**result, 'missing': missing}, indent=1) + '\n')
    with (OUT / f'{name}_curves.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['condition', 'point', 'relearn_route', 'arm', 'step', 'examples_seen', 'robots', 'mean_recovery'])
        writer.writeheader()
        writer.writerows(rows_csv)
    print('\n'.join(lines))
    print(f'Wrote outputs/week8/analysis/{name}_summary.md, .json and {name}_curves.csv')


if __name__ == '__main__':
    main()
