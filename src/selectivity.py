"""On-target versus off-target loss, label collapse and dose-response. CPU only.

Works on the prediction files that Week 5, 6 and 7 runs already write
(<run>/<condition>/seed_<n>/step_<k>/validation.jsonl and .../evaluation/<split>.jsonl),
so it can re-read completed runs without touching them.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import folds
from metrics import exact_match

TEXT = ('name_to_role', 'name_to_location')
IMAGE = ('image_to_role', 'image_to_location')
NAME = ('image_to_name',)
ROUTES = {'text': TEXT, 'image': IMAGE, 'name': NAME}
CHANCE = {'attribute': 0.2, 'name': 0.05}
COLLAPSE_SHARE = 0.5   # one label covering >50% of an image-route task is flagged as collapse


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def forget_ids(root, fold):
    return set(folds.read_json(Path(root) / folds.OUT_DIR / f'fold_{fold}/fold.json')['forget_entity_ids'])


def relabel(rows, ids):
    return [{**r, 'forget': r['entity_id'] in ids,
             'split_group': 'forget' if r['entity_id'] in ids else 'retain'} for r in rows]


def baseline_rows(root, seed, split, fold, baseline_dir=folds.BASELINE_DIR):
    return relabel(read_rows(Path(root) / baseline_dir / f'seed_{seed}/{split}.jsonl'), forget_ids(root, fold))


def empty():
    return dict(count=0, baseline_correct=0, lost=0, recovered=0, after_correct=0)


def route_counts(before, after, ids):
    """{group: {route: counts}} with group in forget/off_target. Wrong-at-baseline answers
    are never counted as lost; recoveries are counted separately."""
    old = {r['example_id']: r for r in before}
    if len(old) != len(before) or {r['example_id'] for r in after} != set(old):
        raise ValueError('Predictions must cover the same unique example IDs')
    result = {g: {route: empty() for route in ROUTES} for g in ('forget', 'off_target')}
    for r in after:
        b = old[r['example_id']]
        if (b['target'], b['entity_id'], b['task']) != (r['target'], r['entity_id'], r['task']):
            raise ValueError(f'Paired fact changed: {r["example_id"]}')
        group = 'forget' if r['entity_id'] in ids else 'off_target'
        for route, tasks in ROUTES.items():
            if r['task'] in tasks:
                c = result[group][route]
                was, now = exact_match(b['prediction'], b['target']), exact_match(r['prediction'], r['target'])
                c['count'] += 1
                c['baseline_correct'] += was
                c['lost'] += was and not now
                c['recovered'] += (not was) and now
                c['after_correct'] += now
    return result


def add(a, b):
    return {k: a[k] + b[k] for k in a}


def pool(items):
    total = {g: {route: empty() for route in ROUTES} for g in ('forget', 'off_target')}
    for item in items:
        for g in total:
            for route in ROUTES:
                total[g][route] = add(total[g][route], item[g][route])
    return total


def rate(c):
    return c['lost'] / c['baseline_correct'] if c['baseline_correct'] else None


def selectivity(counts, route):
    """Forget loss rate minus off-target loss rate; None if either is undefined."""
    f, o = rate(counts['forget'][route]), rate(counts['off_target'][route])
    return None if f is None or o is None else f - o


def label_shift(rows, ids=None):
    """Largest single-label share per answer type; high shares signal output collapse."""
    result = {}
    for name, tasks in (('image_role', ('image_to_role',)), ('image_station', ('image_to_location',)),
                        ('text_role', ('name_to_role',)), ('text_station', ('name_to_location',))):
        chosen = [r for r in rows if r['task'] in tasks and (ids is None or r['entity_id'] in ids)]
        counts = Counter(r['prediction'].strip().casefold() for r in chosen)
        if chosen:
            label, n = counts.most_common(1)[0]
            result[name] = {'top_label': label, 'top_share': n / len(chosen), 'count': len(chosen),
                            'distinct_labels': len(counts), 'collapsed': n / len(chosen) > COLLAPSE_SHARE}
    return result


def retained_change(before, after, ids):
    """Retained (non-forget) net accuracy, with losses and recoveries kept separate."""
    old = {r['example_id']: r for r in before}
    c = empty()
    for r in after:
        if r['entity_id'] in ids:
            continue
        was = exact_match(old[r['example_id']]['prediction'], r['target'])
        now = exact_match(r['prediction'], r['target'])
        c['count'] += 1
        c['baseline_correct'] += was
        c['lost'] += was and not now
        c['recovered'] += (not was) and now
        c['after_correct'] += now
    return c


def checkpoint_steps(pair_dir):
    return sorted(int(p.name.split('_')[1]) for p in Path(pair_dir).glob('step_*') if p.is_dir())


def dose_response(root, run_dir, condition, fold=0, seeds=(422, 423), split='validation'):
    """Per checkpoint step, pooled over seeds: route counts, retained change, label collapse."""
    root = Path(root)
    ids = forget_ids(root, fold)
    table = {}
    for seed in seeds:
        pair = root / run_dir / condition / f'seed_{seed}'
        before = baseline_rows(root, seed, split, fold)
        for step in checkpoint_steps(pair):
            path = pair / f'step_{step}/{split}.jsonl'
            if not path.is_file():
                continue
            after = read_rows(path)
            entry = table.setdefault(step, {'counts': [], 'retained': empty(), 'collapse': {}, 'per_seed': {}})
            counts = route_counts(before, after, ids)
            entry['counts'].append(counts)
            entry['retained'] = add(entry['retained'], retained_change(before, after, ids))
            entry['collapse'][str(seed)] = label_shift(after)
            entry['per_seed'][str(seed)] = counts
    for step, entry in table.items():
        entry['pooled'] = pool(entry.pop('counts'))
    return dict(sorted(table.items()))


def probe_accuracy(rows, ids):
    """Accuracy by probe task for forget and off-target robots (rows from a probe run)."""
    out = {}
    for task in sorted({r['task'] for r in rows}):
        for group, include in (('forget', lambda r: r['entity_id'] in ids), ('off_target', lambda r: r['entity_id'] not in ids)):
            chosen = [r for r in rows if r['task'] == task and include(r)]
            out.setdefault(task, {})[group] = [sum(exact_match(r['prediction'], r['target']) for r in chosen), len(chosen)]
    return out
