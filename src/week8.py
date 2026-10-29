"""Week 8 reactivation (H4): operating points, relearning sets, schedules, recovery metrics, freeze guard.

Pure Python (no torch import) so every rule here can be tested on a CPU-only machine.
GPU orchestration lives in scripts/run_week8.py. Week 3-7 files are imported, never edited.

Vocabulary
- operating point: the Week 7 unlearning checkpoint a reactivation run starts from.
  'strong'   = first saved step whose pooled (both seeds) validation loss of baseline-correct
               forget facts on the condition's *evidence route(s)* reaches the threshold (0.5).
               If no step reaches it, the final step is used and flagged reached_threshold=False.
  'selected' = the Week 7 validation-selected step, only when it is nonzero and differs from strong.
- relearn route: the route whose forget-robot examples are trained during reactivation.
- measure route: the opposite route, never trained during reactivation (the held-out route).
- arm kinds:
  unlearned  = Week 7 unlearned model, relearned on forget robots through the relearn route
  unrelated  = same start, relearned on the fold's related-retain robots instead (generic-repair control)
  acquired   = acquired adapter (no unlearning), relearned like 'unlearned' (ceiling control)
  scratch    = base model + fresh language LoRA, relearned like 'unlearned' (learning-from-nothing control)
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

import selectivity as S
from metrics import exact_match

ROOT = Path(__file__).resolve().parents[1]
FROZEN_FILE = 'configs/week8/FROZEN.json'
ROLES = ('development', 'confirmatory')
SEEDS = [422, 423]
CONDITIONS = ('language_text', 'language_image', 'language_paired', 'vision_image')
CONTROLS = {'control_language_paired': 'language', 'control_vision_image': 'vision'}
COMPONENT = {'language_text': 'language', 'language_image': 'language', 'language_paired': 'language',
             'vision_image': 'vision'}
EVIDENCE_ROUTES = {'language_text': ('text',), 'language_image': ('image',),
                   'language_paired': ('text', 'image'), 'vision_image': ('image',)}
ROUTE_TASKS = {'text': S.TEXT, 'image': S.IMAGE}
OPPOSITE = {'text': 'image', 'image': 'text'}
POINTS = ('strong', 'selected')
KINDS = ('unlearned', 'unrelated', 'acquired', 'scratch')
CONTROL_KINDS = ('unrelated', 'acquired', 'scratch')
SPLITS = ('validation', 'eval', 'robustness')


# ---------------------------------------------------------------- configuration

def _positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def validate_config(config):
    if config['seeds'] != SEEDS:
        raise ValueError('Keep both acquired seeds 422/423')
    if config['role'] not in ROLES or not isinstance(config['fold'], int) or not 0 <= config['fold'] <= 4:
        raise ValueError('role must be development/confirmatory and fold 0-4')
    if (config['role'] == 'development') != (config['fold'] == 0):
        raise ValueError('Fold 0 is the only development fold; folds 1-4 are confirmatory')
    expected_source = ('configs/week7/dev_b_capped.yaml' if config['fold'] == 0
                       else f"configs/week7/confirm_capped_fold{config['fold']}.yaml")
    if config['source_config'] != expected_source:
        raise ValueError(f'source_config must be the frozen Week 7 run for this fold: {expected_source}')
    splits = config['measure_splits']
    if not splits or any(s not in SPLITS for s in splits) or len(set(splits)) != len(splits):
        raise ValueError('measure_splits must be a nonempty list of validation/eval/robustness')
    if config['role'] == 'development' and splits != ['validation']:
        raise ValueError('The development fold measures validation only (fold 0 eval was inspected)')
    o = config['operating_points']
    if o['rule'] != 'route_matched_threshold' or o['fallback'] != 'final_step':
        raise ValueError('Operating-point rule is route_matched_threshold with final_step fallback')
    if not (isinstance(o['threshold'], (int, float)) and 0 < o['threshold'] <= 1):
        raise ValueError('threshold must be in (0, 1]')
    if not o['points'] or any(p not in POINTS for p in o['points']) or o['points'][0] != 'strong':
        raise ValueError("points must start with 'strong' and use strong/selected")
    r = config['relearn']
    if set(r['routes']) != set(CONDITIONS):
        raise ValueError('Declare relearn routes for every condition')
    for condition, routes in r['routes'].items():
        if not routes or any(x not in OPPOSITE for x in routes) or len(set(routes)) != len(routes):
            raise ValueError(f'{condition}: relearn routes must be text/image without repeats')
    steps = r['steps']
    if (not steps or steps[0] != 0 or steps != sorted(set(steps))
            or any(not isinstance(s, int) or isinstance(s, bool) or s < 0 for s in steps) or len(steps) < 2):
        raise ValueError('relearn.steps must start at 0 and strictly increase')
    if not _positive_int(r['batch_size']):
        raise ValueError('batch_size must be a positive integer')
    for key in ('learning_rate', 'max_grad_norm'):
        if not (isinstance(r[key], (int, float)) and math.isfinite(r[key]) and r[key] > 0):
            raise ValueError(f'{key} must be finite and positive')
    if not isinstance(r['gradient_checkpointing'], bool):
        raise ValueError('gradient_checkpointing must be a bool')
    if any(c not in CONTROL_KINDS for c in r['controls']) or len(set(r['controls'])) != len(r['controls']):
        raise ValueError('controls must be drawn from unrelated/acquired/scratch')
    s = config['scratch_lora']
    if (not _positive_int(s['rank']) or s['alpha'] <= 0 or s['dropout'] != 0
            or s['target_modules'] != ['q_proj', 'v_proj']):
        raise ValueError('scratch_lora must match acquisition: q_proj/v_proj, zero dropout')


def examples_seen(step, batch_size):
    return step * batch_size


# ---------------------------------------------------------------- operating points

def evidence_loss(pooled, condition):
    """(lost, baseline_correct) for forget robots on the condition's evidence route(s)."""
    lost = sum(pooled['forget'][r]['lost'] for r in EVIDENCE_ROUTES[condition])
    correct = sum(pooled['forget'][r]['baseline_correct'] for r in EVIDENCE_ROUTES[condition])
    return lost, correct


def attribute_loss(pooled):
    """(lost, baseline_correct) over both attribute routes: the literal reading of the v2 rule."""
    lost = sum(pooled['forget'][r]['lost'] for r in ('text', 'image'))
    correct = sum(pooled['forget'][r]['baseline_correct'] for r in ('text', 'image'))
    return lost, correct


def operating_points(dose, condition, selected_step, settings):
    """Choose operating points from a selectivity.dose_response table (validation only).

    dose: {step: {'pooled': counts}}, pooled over both seeds.
    """
    steps = sorted(dose)
    if not steps or steps[0] != 0:
        raise ValueError('Dose table must include step 0')

    def describe(step, label):
        lost, correct = evidence_loss(dose[step]['pooled'], condition)
        alost, acorrect = attribute_loss(dose[step]['pooled'])
        return {'step': step, 'label': label, 'evidence_routes': list(EVIDENCE_ROUTES[condition]),
                'evidence_lost': lost, 'evidence_baseline_correct': correct,
                'evidence_loss_rate': lost / correct if correct else None,
                'all_attribute_lost': alost, 'all_attribute_baseline_correct': acorrect}

    points = {}
    strong = None
    for step in steps[1:]:
        lost, correct = evidence_loss(dose[step]['pooled'], condition)
        if correct and lost / correct >= settings['threshold'] - 1e-12:
            strong = step
            break
    if strong is None:
        points['strong'] = {**describe(steps[-1], 'strong'), 'reached_threshold': False,
                            'note': 'no step reached the threshold; final step used (max-update point)'}
    else:
        points['strong'] = {**describe(strong, 'strong'), 'reached_threshold': True}
    if 'selected' in settings['points'] and selected_step != 0 and selected_step != points['strong']['step']:
        if selected_step not in dose:
            raise ValueError('Selected step missing from the dose table')
        points['selected'] = describe(selected_step, 'selected')
    return points


# ---------------------------------------------------------------- arms

def arm_id(kind, route, condition=None, point=None):
    if kind not in KINDS or route not in OPPOSITE:
        raise ValueError('Unknown arm kind or route')
    return '__'.join([kind] + ([condition, point] if condition else []) + [f'relearn_{route}'])


def enumerate_arms(config, plan_points):
    """All reactivation arms for one fold. plan_points: {condition: {point: {'step': k, ...}}}."""
    controls = config['relearn']['controls']
    arms = []
    for condition in CONDITIONS:
        for point in POINTS:
            info = plan_points[condition].get(point)
            if info is None:
                continue
            for route in config['relearn']['routes'][condition]:
                base = dict(condition=condition, point=point, source_step=info['step'],
                            relearn_route=route, measure_route=OPPOSITE[route])
                arms.append({'id': arm_id('unlearned', route, condition, point), 'kind': 'unlearned', **base})
                if point == 'strong' and 'unrelated' in controls:
                    arms.append({'id': arm_id('unrelated', route, condition, point), 'kind': 'unrelated', **base})
    routes = sorted({r for rs in config['relearn']['routes'].values() for r in rs})
    for kind in ('acquired', 'scratch'):
        if kind in controls:
            for route in routes:
                arms.append({'id': arm_id(kind, route), 'kind': kind, 'condition': None, 'point': None,
                             'source_step': None, 'relearn_route': route, 'measure_route': OPPOSITE[route]})
    ids = [a['id'] for a in arms]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate arm ids')
    return arms


def heldout_targets(plan_points):
    """(condition, step) pairs for held-out evaluation at strong points, including retain-only controls
    at the strong step of every same-component condition. Deduplicated and sorted."""
    pairs = set()
    for condition in CONDITIONS:
        step = plan_points[condition]['strong']['step']
        pairs.add((condition, step))
        for control, component in CONTROLS.items():
            if component == COMPONENT[condition]:
                pairs.add((control, step))
    return sorted(pairs)


# ---------------------------------------------------------------- relearning data

def relearn_rows(kind, route, text_forget, image_forget, retain, related_ids):
    """Training rows for one arm. Attribute questions only (never image_to_name)."""
    tasks = ROUTE_TASKS[route]
    if kind == 'unrelated':
        rows = [r for r in retain if r['entity_id'] in set(related_ids) and r['task'] in tasks]
    else:
        rows = [r for r in (text_forget if route == 'text' else image_forget) if r['task'] in tasks]
    if not rows:
        raise ValueError(f'No relearning rows for {kind}/{route}')
    if route == 'image' and any(not r['image_path'] for r in rows):
        raise ValueError('Image-route relearning rows need images')
    if route == 'text' and any(r['image_path'] for r in rows):
        raise ValueError('Text-route relearning rows must be text-only')
    ids = [r['example_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate relearning examples')
    return sorted(rows, key=lambda r: r['example_id'])


def schedule(example_ids, batch_size, total_steps, seed):
    """Deterministic batches: a seeded shuffle per epoch, consumed in order, epochs concatenated."""
    ids = sorted(example_ids)
    if not ids or batch_size < 1:
        raise ValueError('Need examples and a positive batch size')
    pool, batches, epoch = [], [], 0
    while len(batches) < total_steps:
        while len(pool) < batch_size:
            epoch += 1
            order = list(ids)
            random.Random(seed * 1000 + epoch).shuffle(order)
            pool += order
        batches.append(pool[:batch_size])
        pool = pool[batch_size:]
    return batches


# ---------------------------------------------------------------- recovery metrics

def correct(row):
    return exact_match(row['prediction'], row['target'])


def forgotten_facts(acquired_rows, start_rows, ids, route):
    """Forget-robot facts on `route` correct in the acquired model and wrong at relearn step 0."""
    base = {r['example_id']: r for r in acquired_rows}
    out = []
    for r in start_rows:
        if r['entity_id'] in ids and r['task'] in ROUTE_TASKS[route]:
            b = base[r['example_id']]
            if b['target'] != r['target']:
                raise ValueError(f'Paired fact changed: {r["example_id"]}')
            if correct(b) and not correct(r):
                out.append(r['example_id'])
    return sorted(out)


def baseline_correct_facts(acquired_rows, ids, route):
    return sorted(r['example_id'] for r in acquired_rows
                  if r['entity_id'] in ids and r['task'] in ROUTE_TASKS[route] and correct(r))


def per_entity_correct(rows, example_ids):
    """{entity: [correct, n]} restricted to example_ids (must all be present)."""
    by = {r['example_id']: r for r in rows}
    missing = set(example_ids) - set(by)
    if missing:
        raise ValueError(f'Predictions missing {len(missing)} facts')
    out = {}
    for i in example_ids:
        r = by[i]
        c = out.setdefault(r['entity_id'], [0, 0])
        c[0] += correct(r)
        c[1] += 1
    return out


def merge_counts(items):
    out = {}
    for item in items:
        for e, (c, n) in item.items():
            t = out.setdefault(e, [0, 0])
            t[0] += c
            t[1] += n
    return out


def auc(curve, steps):
    """Mean recovery over the nonzero steps. curve: {step: rate}."""
    values = [curve[s] for s in steps if s > 0]
    return sum(values) / len(values) if values else None


def steps_to(curve, steps, level=0.5):
    """First nonzero step whose rate reaches level, or None (censored)."""
    for s in steps:
        if s > 0 and curve[s] >= level - 1e-12:
            return s
    return None


def bootstrap(values, n=10000, seed=8):
    """Percentile 95% interval of the mean over units (robots)."""
    if not values:
        return None, None
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(n))
    return means[int(0.025 * n)], means[min(n - 1, int(0.975 * n))]


# ---------------------------------------------------------------- freeze guard

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def frozen_guard(config, config_path, root=ROOT, code_hashes=None):
    """Confirmatory configs run only if configs/week8/FROZEN.json lists their exact bytes and code."""
    if config['role'] != 'confirmatory':
        return
    path = Path(root) / FROZEN_FILE
    if not path.is_file():
        raise ValueError('Confirmatory reactivation needs configs/week8/FROZEN.json; run scripts/freeze_week8.py after the pilot')
    frozen = json.loads(path.read_text())
    relative = str(Path(config_path).resolve().relative_to(Path(root).resolve()))
    if frozen['configs'].get(relative) != sha256_bytes(Path(config_path).read_bytes()):
        raise ValueError(f'{relative} is not the frozen file (missing or changed since the Week 8 freeze)')
    if code_hashes is not None and frozen['code_sha256'] != code_hashes:
        raise ValueError('Week 8 code changed since the freeze; confirmatory runs must use frozen code')
