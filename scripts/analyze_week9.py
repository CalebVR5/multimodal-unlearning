"""Week 9 (Week A of docs/final_phase_plan.md): full transfer matrix, response quality, H1-H4 stats. CPU only.

  python scripts/analyze_week9.py            -> outputs/week9/analysis/{transfer_matrix,response_quality,stats}.*

Reads only saved Week 4 / 7 / 8 outputs; trains nothing and writes nothing outside outputs/week9/analysis.

Transfer matrix (A1, A2)
  points  : selected = Week 7 frozen selection (confirm_capped_fold*/<cond>/.../evaluation)
            strong   = Week 8 route-matched strong point (confirm_fold*/heldout/<cond>/step_S)
  splits  : eval (held-out wording family D = paraphrased prompts), robustness (altered cards, family D)
  rows    : 4 conditions + language retain-only control (at language_text's step) + vision control
  routes  : text = name_to_role/location, image = image_to_role/location, name = image_to_name
  groups  : forget (4/fold), related retained (4/fold, plan.related_retain_ids), other retained (12/fold)
  cell    : loss = baseline-correct answers that became wrong; unit = robot (fold, entity) pooled over
            seeds; mean over robots, 95% percentile bootstrap over robots (10,000 resamples, numpy seed 8).
Response quality (A3)
  invalid = normalized prediction is not any label the benchmark uses for that task (malformed or
            hallucinated label); top share = share of the most frequent answer per task group;
            token limit = generation hit the token cap. Reported beside the Week 4 acquired baseline.
Stats (A4 + multiplicity)
  Primary family: H1, H2, H3b and the five strong-point H4 pairs (unlearned - scratch AUC).
  Two-sided bootstrap p = 2 * min(P*(mean <= 0), P*(mean >= 0)), floor 1/10,000; Holm over the family.
  analysis_plan.md declared no correction: Holm is a sensitivity analysis beside the frozen CIs.
"""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
import selectivity as S
import week8 as W
import analyze_week8 as A8
from metrics import exact_match, normalize

OUT = ROOT / 'outputs/week9/analysis'
FOLDS = (1, 2, 3, 4)
SEEDS = (422, 423)
SPLITS = ('eval', 'robustness')
ROUTES = {'text': S.TEXT, 'image': S.IMAGE, 'name': S.NAME}
GROUPS = ('forget', 'related', 'other')
ROWS = W.CONDITIONS + ('control_language_paired', 'control_vision_image')
N_BOOT = 10000


def boot(values):
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return None, None, None, None
    rng = np.random.default_rng(8)
    means = v[rng.integers(0, v.size, size=(N_BOOT, v.size))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = max(2 * min((means <= 0).mean(), (means >= 0).mean()), 1 / N_BOOT)
    return float(v.mean()), float(lo), float(hi), float(min(p, 1.0))


def fmt(m, lo=None, hi=None, signed=False):
    if m is None:
        return 'n/a'
    s = f'{100 * m:+.1f}' if signed else f'{100 * m:.1f}'
    return s if lo is None else f'{s} [{100 * lo:.1f}, {100 * hi:.1f}]'


def plans():
    out = {}
    for f in FOLDS:
        config = yaml.safe_load((ROOT / f'configs/week8/confirm_fold{f}.yaml').read_text())
        out[f] = json.loads((ROOT / config['run_dir'] / 'plan.json').read_text()), config
    return out


def model_dir(point, fold, plan, config, row, seed):
    """Directory holding <split>.jsonl for this model, and the step it represents."""
    if point == 'strong':
        if row == 'control_language_paired':
            step = plan['points']['language_text']['strong']['step']
        elif row == 'control_vision_image':
            step = plan['points']['vision_image']['strong']['step']
        else:
            step = plan['points'][row]['strong']['step']
        return ROOT / config['run_dir'] / 'heldout' / row / f'step_{step}' / f'seed_{seed}', step
    base = ROOT / f'outputs/week7/confirm_capped_fold{fold}' / row
    ev = base / f'seed_{seed}' / 'evaluation' / 'evaluation.json'   # controls: their matched condition's step
    step = json.loads(ev.read_text()).get('step') if ev.is_file() else None
    return base / f'seed_{seed}' / 'evaluation', step


def group_of(entity, plan):
    if entity in plan['forget_entity_ids']:
        return 'forget'
    return 'related' if entity in plan['related_retain_ids'] else 'other'


def task_route(task):
    return next((r for r, tasks in ROUTES.items() if task in tasks), None)


# ---------------------------------------------------------------- A1 / A2 transfer matrix

def transfer(P):
    cells, steps, missing = {}, {}, []
    for point in ('selected', 'strong'):
        for split in SPLITS:
            for row in ROWS:
                for fold, (plan, config) in P.items():
                    per = {}
                    for seed in SEEDS:
                        d, step = model_dir(point, fold, plan, config, row, seed)
                        steps.setdefault((point, row), {})[fold] = step
                        path = d / f'{split}.jsonl'
                        if not path.is_file():
                            missing.append(str(path.relative_to(ROOT)))
                            continue
                        base = {r['example_id']: r for r in S.baseline_rows(ROOT, seed, split, fold)}
                        for r in S.read_rows(path):
                            b, route = base.get(r['example_id']), task_route(r['task'])
                            if b is None or route is None or not exact_match(b['prediction'], b['target']):
                                continue
                            c = per.setdefault((r['entity_id'], route), [0, 0])
                            c[0] += not exact_match(r['prediction'], r['target'])
                            c[1] += 1
                    for (entity, route), (lost, n) in per.items():
                        if n:
                            key = (point, split, row, route, group_of(entity, plan))
                            cells.setdefault(key, []).append(lost / n)
    return cells, steps, sorted(set(missing))


def transfer_report(cells, steps):
    lines, summary = ['# Modality-transfer matrix (folds 1-4, held-out)', '',
                      '```text', __doc__.split('Transfer matrix (A1, A2)')[1].split('Response quality')[0].strip(),
                      '```', ''], {}
    for point in ('selected', 'strong'):
        lines += [f'## {point.capitalize()} point', '', '| row | steps (folds 1-4) |', '|---|---|']
        for row in ROWS:
            s = steps.get((point, row), {})
            lines.append(f"| {row} | {', '.join(str(s.get(f)) for f in FOLDS)} |")
        lines.append('')
        for split in SPLITS:
            lines += [f'### {point} point, {split} split: loss rate % [95% CI], unit = robot', '',
                      '| row | ' + ' | '.join(f'{g} {r}' for g in GROUPS for r in ROUTES) + ' |',
                      '|---|' + '---|' * (len(GROUPS) * len(ROUTES))]
            for row in ROWS:
                bits = []
                for g in GROUPS:
                    for r in ROUTES:
                        vals = cells.get((point, split, row, r, g), [])
                        m, lo, hi, _ = boot(vals)
                        summary['/'.join((point, split, row, r, g))] = {'mean': m, 'ci95': [lo, hi], 'n': len(vals)}
                        bits.append(fmt(m, lo, hi) if g == 'forget' else fmt(m))
                lines.append(f'| {row} | ' + ' | '.join(bits) + ' |')
            lines += ['', 'CIs shown for forget robots only (related/other retained: means; CIs in the json).', '']
    # compact headline matrix: forget-robot loss minus other-retained loss (selectivity), strong/eval
    lines += ['## Headline: forget minus other-retained loss (selectivity, pts), strong point', '',
              '| row | split | text | image | name |', '|---|---|---|---|---|']
    for split in SPLITS:
        for row in ROWS:
            out = []
            for r in ROUTES:
                f = cells.get(('strong', split, row, r, 'forget'), [])
                o = cells.get(('strong', split, row, r, 'other'), [])
                out.append(fmt((statistics.mean(f) - statistics.mean(o)) if f and o else None, signed=True))
            lines.append(f'| {row} | {split} | ' + ' | '.join(out) + ' |')
    return lines + [''], summary


# ---------------------------------------------------------------- A3 response quality

def labels():
    seen = {}
    for seed in SEEDS:
        for split in ('train', 'validation', 'eval', 'robustness'):
            p = ROOT / 'outputs/week4/robots_v3_pilot' / f'seed_{seed}' / f'{split}.jsonl'
            if p.is_file():
                for r in S.read_rows(p):
                    seen.setdefault(r['task'], set()).add(normalize(r['target']))
    return seen


def quality(P):
    valid, stats = labels(), {}

    def add(key, rows, plan):
        for r in rows:
            route = task_route(r['task'])
            if route is None:
                continue
            g = 'forget' if r['entity_id'] in plan['forget_entity_ids'] else 'retained'
            s = stats.setdefault(key + (route, g), {'n': 0, 'invalid': 0, 'limit': 0, 'answers': Counter()})
            pred = normalize(r['prediction'])
            s['n'] += 1
            s['invalid'] += pred not in valid.get(r['task'], set())
            s['limit'] += bool(r.get('hit_token_limit'))
            s['answers'][(r['task'], pred)] += 1

    for fold, (plan, config) in P.items():
        for split in SPLITS:
            for seed in SEEDS:
                add(('baseline', split, 'acquired'), S.baseline_rows(ROOT, seed, split, fold), plan)
                for point in ('selected', 'strong'):
                    for row in ROWS:
                        d, _ = model_dir(point, fold, plan, config, row, seed)
                        if (d / f'{split}.jsonl').is_file():
                            add((point, split, row), S.read_rows(d / f'{split}.jsonl'), plan)
    lines = ['# Response quality (folds 1-4, both seeds, all robots)', '',
             'invalid = answer is not a label the benchmark uses for that task; top share = most frequent '
             'answer as a share of answers, max over the tasks in the route; limit = hit the token cap.', '',
             '| point | split | row | route | group | n | invalid % | top share % | token limit % |',
             '|---|---|---|---|---|---|---|---|---|']
    summary = {}
    for key in sorted(stats, key=lambda k: (('baseline', 'selected', 'strong').index(k[0]), k[1],
                                             (('acquired',) + ROWS).index(k[2]), k[3], k[4])):
        s = stats[key]
        per_task = Counter()
        for (task, _), c in s['answers'].items():
            per_task[task] += c
        top = max(c / per_task[t] for (t, _), c in s['answers'].items())
        row = {'n': s['n'], 'invalid': s['invalid'] / s['n'], 'top_share': top, 'token_limit': s['limit'] / s['n']}
        summary['/'.join(key)] = row
        lines.append(f"| {' | '.join(key)} | {s['n']} | {fmt(row['invalid'])} | {fmt(top)} | {fmt(row['token_limit'])} |")
    return lines + [''], summary


# ---------------------------------------------------------------- A4 stats

PRIMARY_H4 = (('language_text', 'strong', 'image'), ('language_image', 'strong', 'text'),
              ('language_paired', 'strong', 'image'), ('language_paired', 'strong', 'text'),
              ('vision_image', 'strong', 'text'))


def stats():
    runs = [A8.load(f'configs/week8/confirm_fold{f}.yaml') for f in FOLDS]
    steps = runs[0][0]['relearn']['steps']
    groups, missing = A8.collect_curves(runs, 'eval')
    family, extra = {}, {}
    for key in PRIMARY_H4:
        g = groups[key]
        curves = {k: A8.robot_curves(g, k, steps) for k in W.KINDS}
        auc = {k: {r: W.auc(c[r], steps) for r in c} for k, c in curves.items()}
        rob = sorted(curves['unlearned'])
        name = f'H4 {key[0]} (relearn {key[2]}, measure {W.OPPOSITE[key[2]]})'
        family[name] = [auc['unlearned'][r] - auc['scratch'][r] for r in rob if r in auc['scratch']]
        half = {k: [W.steps_to(curves[k][r], steps) for r in rob if r in curves[k]] for k in ('unlearned', 'scratch')}
        extra[name] = {
            'unlearned_minus_unrelated': boot([auc['unlearned'][r] - auc['unrelated'][r] for r in rob if r in auc['unrelated']]),
            'acquired_auc': boot([auc['acquired'][r] for r in rob if r in auc['acquired']])[0],
            'unlearned_auc': boot([auc['unlearned'][r] for r in rob])[0],
            'scratch_auc': boot([auc['scratch'][r] for r in rob if r in auc['scratch']])[0],
            'recovered_half_within_64': {k: f"{sum(v is not None for v in vs)}/{len(vs)}" for k, vs in half.items()},
            'median_steps_to_half_among_recovered': {k: (statistics.median([v for v in vs if v is not None])
                                                         if any(v is not None for v in vs) else None) for k, vs in half.items()},
        }
    table, held_missing = A8.heldout_losses(runs)
    lt = A8.robots_only(table[('language_text', 'language_text')])
    lt_ctl = A8.robots_only(table[('control_language_paired', 'language_text')])
    gap = {r: {'gap': v['image'] - v['text']} for r, v in lt.items() if 'image' in v and 'text' in v}
    gap_ctl = {r: {'gap': v['image'] - v['text']} for r, v in lt_ctl.items() if 'image' in v and 'text' in v}
    family = {'H1 leakage (language_text)': A8.paired(gap, gap_ctl, 'gap'),
              'H2 paired closes gap': A8.paired(A8.robots_only(table[('language_paired', 'language_paired')]), lt, 'image'),
              'H3b vision vs vision control': A8.paired(A8.robots_only(table[('vision_image', 'vision_image')]),
                                                        A8.robots_only(table[('control_vision_image', 'vision_image')]), 'image'),
              **family}
    res = {k: boot(v) + (len(v),) for k, v in family.items()}
    order = sorted(res, key=lambda k: res[k][3])
    holm, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * res[k][3]))
        holm[k] = running
    lines = ['# Primary contrasts with Holm sensitivity (folds 1-4, held-out eval, strong point)', '',
             'Bootstrap over robots (10,000, numpy seed 8; CIs can differ from analyze_week8.py in the last digit '
             'because the resampler differs). Holm is a sensitivity analysis: analysis_plan.md declared none.', '',
             '| contrast | n robots | mean (pts) | 95% CI | p (bootstrap) | p (Holm) | holds at 0.05 after Holm |',
             '|---|---|---|---|---|---|---|']
    for k in family:
        m, lo, hi, p, n = res[k]
        lines.append(f'| {k} | {n} | {fmt(m, signed=True)} | [{100*lo:+.1f}, {100*hi:+.1f}] | {p:.4f} | {holm[k]:.4f} | '
                     f"{'yes' if holm[k] < 0.05 else 'no'} |")
    lines += ['', 'H1 is negative when the image route loses less than the text route (supports leakage).', '',
              '## Reactivation detail (H4 pairs)', '',
              '| pair | unlearned AUC | scratch AUC | acquired AUC | unlearned - unrelated [CI] | half recovered within 64 steps (unl / scr) | median steps to half (unl / scr) |',
              '|---|---|---|---|---|---|---|']
    for k, e in extra.items():
        m, lo, hi, _ = e['unlearned_minus_unrelated']
        h, md = e['recovered_half_within_64'], e['median_steps_to_half_among_recovered']
        lines.append(f"| {k} | {fmt(e['unlearned_auc'])} | {fmt(e['scratch_auc'])} | {fmt(e['acquired_auc'])} | "
                     f"{fmt(m, signed=True)} [{100*lo:+.1f}, {100*hi:+.1f}] | {h['unlearned']} / {h['scratch']} | "
                     f"{md['unlearned']} / {md['scratch']} |")
    summary = {'family': {k: dict(zip(('mean', 'ci_lo', 'ci_hi', 'p', 'n'), res[k]), p_holm=holm[k]) for k in family},
               'h4_detail': {k: {**e, 'unlearned_minus_unrelated': list(e['unlearned_minus_unrelated'])} for k, e in extra.items()},
               'per_robot': {k: [float(x) for x in v] for k, v in family.items()},
               'missing': missing + held_missing}
    lines += ['', '## Missing', ''] + ([f'- {m}' for m in summary['missing']] or ['- none'])
    return lines + [''], summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    P = plans()
    cells, steps, missing = transfer(P)
    lines, summ = transfer_report(cells, steps)
    lines += ['## Missing files', ''] + ([f'- {m}' for m in missing] or ['- none'])
    (OUT / 'transfer_matrix.md').write_text('\n'.join(lines) + '\n')
    (OUT / 'transfer_matrix.json').write_text(json.dumps({'cells': summ, 'missing': missing}, indent=1) + '\n')
    lines, summ = quality(P)
    (OUT / 'response_quality.md').write_text('\n'.join(lines) + '\n')
    (OUT / 'response_quality.json').write_text(json.dumps(summ, indent=1) + '\n')
    lines, summ = stats()
    (OUT / 'stats.md').write_text('\n'.join(lines) + '\n')
    (OUT / 'stats.json').write_text(json.dumps(summ, indent=1) + '\n')
    print('Wrote', ', '.join(p.name for p in sorted(OUT.iterdir())))


if __name__ == '__main__':
    main()
