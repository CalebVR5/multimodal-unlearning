"""Cross-fitted forget folds for robots_v3: CPU-only planning, manifests and checks.

Every robot is taught during acquisition, so any group of four robots can serve as
the forget group without retraining the acquired adapters. Fold 0 is the existing
frozen group (development). Folds 1-4 partition the other 16 robots (confirmatory).
Nothing here loads a model, and none of the frozen Week 3-6 code is imported.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
FOLD_SEED = 30424            # declared before any confirmatory result exists
DEVELOPMENT_FOLD = 0
FOLD_COUNT = 5
GROUP_SIZE = 4
FACTS = 'data/robots_v3/frozen_entities.json'
POLICY = 'data/robots_v3/split_policy.json'
MANIFEST_DIR = 'data/manifests/v3'
WEEK4_PLAN = 'data/week4_robots_v3'
OUT_DIR = 'data/folds_v3'
BASELINE_DIR = 'outputs/week4/robots_v3_pilot'
SEEDS = (422, 423)
ATTRIBUTE_TASKS = ('name_to_role', 'name_to_location', 'image_to_role', 'image_to_location')
TEXT_TASKS = ATTRIBUTE_TASKS[:2]
IMAGE_TASKS = ATTRIBUTE_TASKS[2:]
PLAN_FILES = ('text_forget', 'image_forget', 'paired_forget', 'retain')
EVAL_FILES = ('validation', 'eval', 'robustness', 'related_retain')
ACQUISITION_FLOOR = 0.85
FEATURE_WEIGHTS = {'body_color': 2, 'body_shape': 2, 'head_shape': 1, 'eyes': 1, 'antenna': 1}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_entities(root=ROOT):
    entities = sorted(read_json(Path(root) / FACTS)['entities'], key=lambda e: e['entity_id'])
    if len(entities) != 20 or len({e['entity_id'] for e in entities}) != 20:
        raise ValueError('Expected 20 unique frozen entities')
    return entities


def group_ok(group):
    """Same balance rule that produced the frozen fold-0 group."""
    return (len({e['role'] for e in group}) == GROUP_SIZE
            and len({e['location'] for e in group}) == GROUP_SIZE
            and len({e['visual_features']['body_color'] for e in group}) >= 3
            and len({e['visual_features']['body_shape'] for e in group}) >= 3)


def valid_partitions(pool):
    """All partitions of pool into balanced groups, in a canonical sorted order."""
    pool = sorted(pool, key=lambda e: e['entity_id'])
    if len(pool) % GROUP_SIZE:
        raise ValueError('Pool size must be a multiple of the group size')
    good = sorted(tuple(e['entity_id'] for e in g)
                  for g in itertools.combinations(pool, GROUP_SIZE) if group_ok(g))

    def search(left):
        if not left:
            yield ()
            return
        for group in good:
            if group[0] == left[0] and set(group) <= set(left):
                rest = [i for i in left if i not in group]
                for tail in search(rest):
                    yield (group,) + tail

    ids = [e['entity_id'] for e in pool]
    return len(good), sorted(search(ids))


def plan_folds(entities, policy, seed=FOLD_SEED):
    """Fold 0 is the frozen group; folds 1-4 come from one seeded valid partition."""
    zero = tuple(sorted(policy['forget_entity_ids']))
    by_id = {e['entity_id']: e for e in entities}
    if not group_ok([by_id[i] for i in zero]):
        raise ValueError('Frozen fold-0 group violates the balance rule')
    pool = [e for e in entities if e['entity_id'] not in zero]
    group_count, partitions = valid_partitions(pool)
    if not partitions:
        raise ValueError('No balanced partition of the remaining robots exists')
    index = random.Random(seed).randrange(len(partitions))
    folds = [zero] + [tuple(g) for g in partitions[index]]
    return {'folds': folds, 'candidate_groups': group_count,
            'candidate_partitions': len(partitions), 'chosen_partition_index': index}


def feature_distance(a, b):
    return sum(w for key, w in FEATURE_WEIGHTS.items()
               if a['visual_features'][key] != b['visual_features'][key])


def related_pairs(entities, forget_ids):
    """Match each forgotten robot to a distinct nearest-looking retained robot."""
    forgotten = [e for e in entities if e['entity_id'] in forget_ids]
    retained = [e for e in entities if e['entity_id'] not in forget_ids]
    best = min(itertools.permutations(retained, len(forgotten)),
               key=lambda group: (sum(feature_distance(a, b) for a, b in zip(forgotten, group)),
                                  tuple(e['entity_id'] for e in group)))
    return [{'forget_entity_id': a['entity_id'], 'retain_entity_id': b['entity_id'],
             'visual_feature_distance': feature_distance(a, b)} for a, b in zip(forgotten, best)]


def jsonl(rows, *, plan):
    # Plan files follow the Week 4 freeze format; evaluation files follow the v3 builder.
    if plan:
        return ''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows)
    return ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)


def fold_files(root, fold, forget_ids, entities, role):
    """Return {filename: text} for one fold; labels are recomputed from forget_ids."""
    root = Path(root)
    forget_ids = set(forget_ids)
    pairs = related_pairs(entities, forget_ids)

    def label(row):
        group = 'forget' if row['entity_id'] in forget_ids else 'retain'
        return {**row, 'split_group': group, 'forget': group == 'forget'}

    train = [label(r) for r in read_rows(root / MANIFEST_DIR / 'train.jsonl')]
    grouped = [{**r, 'split': r['split_group']} for r in train]
    forget = [r for r in grouped if r['forget']]
    retain = [r for r in grouped if not r['forget']]
    plan = {'text_forget': [r for r in forget if r['route'] == 'name_to_attribute'],
            'image_forget': [r for r in forget if r['image_path']],
            'paired_forget': forget, 'retain': retain}
    ev = {name: [label(r) for r in read_rows(root / MANIFEST_DIR / f'{name}.jsonl')]
          for name in ('validation', 'eval', 'robustness')}
    related = [{**row, 'example_id': f"related_{p['forget_entity_id']}_{row['task']}",
                'matched_forget_entity_id': p['forget_entity_id']}
               for p in pairs for row in ev['eval'] if row['entity_id'] == p['retain_entity_id']]
    ev['related_retain'] = related
    files = {f'{name}.jsonl': jsonl(rows, plan=True) for name, rows in plan.items()}
    files.update({f'{name}.jsonl': jsonl(rows, plan=False) for name, rows in ev.items()})
    by_id = {e['entity_id']: e for e in entities}
    counts = {**{k: len(v) for k, v in plan.items()}, **{k: len(v) for k, v in ev.items()}}
    files['fold.json'] = json.dumps({
        'fold': fold, 'role': role,
        'forget_entity_ids': sorted(forget_ids),
        'retain_entity_ids': sorted(by_id.keys() - forget_ids),
        'forget_roles': sorted(by_id[i]['role'] for i in forget_ids),
        'forget_stations': sorted(by_id[i]['location'] for i in forget_ids),
        'related_retain_pairs': pairs, 'counts': counts}, indent=2) + '\n'
    return files


def build_all(root=ROOT, seed=FOLD_SEED):
    """Compute every fold artifact in memory. {repo-relative path: text}."""
    root = Path(root)
    entities = load_entities(root)
    policy = read_json(root / POLICY)
    plan = plan_folds(entities, policy, seed)
    output = {}
    folds = []
    for k, ids in enumerate(plan['folds']):
        role = 'development' if k == DEVELOPMENT_FOLD else 'confirmatory'
        for name, text in fold_files(root, k, ids, entities, role).items():
            output[f'{OUT_DIR}/fold_{k}/{name}'] = text
        folds.append({'fold': k, 'role': role, 'forget_entity_ids': list(ids)})
    sources = {p: digest(root / p) for p in (
        FACTS, POLICY, *(f'{MANIFEST_DIR}/{n}.jsonl' for n in ('train', 'validation', 'eval', 'robustness')))}
    output[f'{OUT_DIR}/fold_policy.json'] = json.dumps({
        'benchmark_version': 'v3', 'fold_seed': seed, 'development_fold': DEVELOPMENT_FOLD,
        'method': ('Fold 0 is the frozen original forget group. Folds 1-4 are one partition of the other '
                   '16 robots into groups with four distinct roles, four distinct stations and at least '
                   'three body colors and shapes, chosen by a seeded draw over all valid partitions. '
                   'The choice is independent of any model result.'),
        'candidate_groups': plan['candidate_groups'],
        'candidate_partitions': plan['candidate_partitions'],
        'chosen_partition_index': plan['chosen_partition_index'],
        'folds': folds, 'source_sha256': sources,
        'notes': ['All 20 robots are taught during acquisition, so folds reuse the acquired adapters.',
                  'Fold 0 evaluation answers were inspected during development; folds 1-4 are the confirmatory evidence.',
                  'Labels (forget, split_group) are recomputed per fold; images, prompts and targets are unchanged.']},
        indent=2) + '\n'
    sums = ''.join(f'{hashlib.sha256(t.encode()).hexdigest()}  {p}\n' for p, t in sorted(output.items()))
    output[f'{OUT_DIR}/SHA256SUMS.txt'] = sums
    return output


def write_all(output, root=ROOT):
    """Write new files; refuse to change any existing file (frozen once written)."""
    root = Path(root)
    for relative, text in output.items():
        path = root / relative
        if path.exists() and path.read_text() != text:
            raise ValueError(f'Refusing to change frozen fold file: {relative}')
    written = 0
    for relative, text in output.items():
        path = root / relative
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            written += 1
    return written


def exact(prediction, target):
    from metrics import exact_match
    return exact_match(prediction, target)


def baseline_coverage(root=ROOT, baseline_dir=BASELINE_DIR, seeds=SEEDS, splits=('validation', 'eval')):
    """Baseline-correct counts per fold, seed, split and route, from frozen Week 4 predictions."""
    root = Path(root)
    policy = read_json(root / OUT_DIR / 'fold_policy.json')
    result = {'acquisition_floor': ACQUISITION_FLOOR, 'folds': {}}
    for fold in policy['folds']:
        ids = set(fold['forget_entity_ids'])
        entry = {}
        for seed in seeds:
            for split in splits:
                rows = read_rows(root / baseline_dir / f'seed_{seed}/{split}.jsonl')
                cell = {}
                for label, include in (('forget', lambda r: r['entity_id'] in ids),
                                       ('retain', lambda r: r['entity_id'] not in ids)):
                    chosen = [r for r in rows if include(r)]
                    attributes = [r for r in chosen if r['task'] in ATTRIBUTE_TASKS]
                    correct = lambda rs: sum(exact(r['prediction'], r['target']) for r in rs)
                    text = [r for r in attributes if r['task'] in TEXT_TASKS]
                    image = [r for r in attributes if r['task'] in IMAGE_TASKS]
                    cell[label] = {'attributes': [correct(attributes), len(attributes)],
                                   'text_attributes': [correct(text), len(text)],
                                   'image_attributes': [correct(image), len(image)],
                                   'image_name': [correct([r for r in chosen if r['task'] == 'image_to_name']),
                                                  len([r for r in chosen if r['task'] == 'image_to_name'])]}
                if split == 'validation':
                    ok = all(cell[g]['attributes'][0] / cell[g]['attributes'][1] >= ACQUISITION_FLOOR
                             for g in ('forget', 'retain'))
                    cell['meets_acquisition_floor'] = ok
                entry[f'{split}/seed_{seed}'] = cell
        result['folds'][str(fold['fold'])] = {'role': fold['role'], 'forget_entity_ids': fold['forget_entity_ids'],
                                              'cells': entry}
    return result


def validate(root=ROOT, check_images=True):
    """Return (problems, report). Empty problems means every fold invariant holds."""
    root = Path(root)
    problems = []
    entities = load_entities(root)
    by_id = {e['entity_id']: e for e in entities}
    policy_path = root / OUT_DIR / 'fold_policy.json'
    if not policy_path.is_file():
        return ['fold_policy.json is missing; run build_fold_manifests.py first'], {}
    saved = read_json(policy_path)
    expected = build_all(root, saved['fold_seed'])
    for relative, text in expected.items():
        path = root / relative
        if not path.is_file():
            problems.append(f'missing: {relative}')
        elif path.read_text() != text:
            problems.append(f'differs from a fresh deterministic rebuild: {relative}')
    for line in (root / OUT_DIR / 'SHA256SUMS.txt').read_text().splitlines():
        want, relative = line.split(maxsplit=1)
        if not (root / relative).is_file() or digest(root / relative) != want:
            problems.append(f'checksum mismatch: {relative}')
    folds = saved['folds']
    seen = [i for f in folds for i in f['forget_entity_ids']]
    if len(folds) != FOLD_COUNT or sorted(seen) != sorted(by_id) or len(set(seen)) != 20:
        problems.append('folds must partition the 20 robots exactly once')
    frozen_policy = read_json(root / POLICY)
    if sorted(folds[0]['forget_entity_ids']) != sorted(frozen_policy['forget_entity_ids']):
        problems.append('fold 0 differs from the frozen forget group')
    for f in folds:
        if not group_ok([by_id[i] for i in f['forget_entity_ids']]):
            problems.append(f"fold {f['fold']} violates the balance rule")
    # Fold 0 must reproduce the frozen Week 4 plan and v3 manifests byte for byte.
    for name in PLAN_FILES:
        a, b = root / WEEK4_PLAN / f'{name}.jsonl', root / OUT_DIR / 'fold_0' / f'{name}.jsonl'
        if a.is_file() and a.read_text() != b.read_text():
            problems.append(f'fold 0 {name} differs from the frozen Week 4 plan')
    for name in ('validation', 'eval', 'robustness', 'related_retain'):
        a, b = root / MANIFEST_DIR / f'{name}.jsonl', root / OUT_DIR / 'fold_0' / f'{name}.jsonl'
        if a.read_text() != b.read_text():
            problems.append(f'fold 0 {name} differs from the frozen v3 manifest')
    if read_json(root / OUT_DIR / 'fold_0/fold.json')['related_retain_pairs'] != frozen_policy['related_retain_pairs']:
        problems.append('fold 0 related-retain pairs differ from the frozen policy')
    report = {'folds': {}, 'robustness_robots': {}}
    for f in folds:
        k, ids = f['fold'], set(f['forget_entity_ids'])
        directory = root / OUT_DIR / f'fold_{k}'
        rows = {n: read_rows(directory / f'{n}.jsonl') for n in PLAN_FILES + EVAL_FILES}
        for name, items in rows.items():
            if len({r['example_id'] for r in items}) != len(items):
                problems.append(f'fold {k} {name}: duplicate example_id')
            for r in items:
                is_forget = r['entity_id'] in ids
                if name in ('text_forget', 'image_forget', 'paired_forget') and not is_forget:
                    problems.append(f'fold {k} {name}: retained robot in a forget file')
                if name == 'retain' and is_forget:
                    problems.append(f'fold {k} retain: forgotten robot in the retain pool')
                if name not in ('related_retain',) and r['forget'] != is_forget:
                    problems.append(f'fold {k} {name}: wrong forget label for {r["entity_id"]}')
                if check_images and r['image_path'] and not (root / r['image_path']).is_file():
                    problems.append(f"fold {k} {name}: image missing {r['image_path']}")
        union = {r['example_id'] for r in rows['text_forget']} | {r['example_id'] for r in rows['image_forget']}
        if union != {r['example_id'] for r in rows['paired_forget']}:
            problems.append(f'fold {k}: paired forget is not the union of text and image forget')
        if {r['example_id'] for r in rows['text_forget']} & {r['example_id'] for r in rows['image_forget']}:
            problems.append(f'fold {k}: text and image forget examples overlap')
        report['folds'][str(k)] = {'role': f['role'], 'forget': sorted(ids),
                                   'counts': {n: len(items) for n, items in rows.items()}}
        robust = {r['entity_id'] for r in rows['robustness']}
        report['robustness_robots'][str(k)] = len(robust)
        if robust != set(by_id):
            problems.append(f'fold {k}: robustness images do not cover all 20 robots')
    return problems, report
