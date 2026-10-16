"""Cross-route retrieval metrics; no model loading or checkpoint tuning."""
from collections import Counter

from metrics import exact_match
from week4 import paired_changes

TASKS = ('name_to_role', 'name_to_location', 'image_to_role',
         'image_to_location', 'image_to_name')
ROUTES = {'text_attributes': TASKS[:2], 'image_attributes': TASKS[2:4],
          'image_name': TASKS[4:]}


def changes(before, after):
    if not before and not after:
        return dict(count=0, baseline_correct=0, after_correct=0, newly_incorrect=0,
                    recovered=0, already_incorrect=0, loss_of_baseline_correct_rate=None,
                    accuracy_change=None, baseline_accuracy=None, after_accuracy=None)
    result = paired_changes(before, after)['overall']
    return {**result, 'baseline_accuracy': result['baseline_correct'] / result['count'],
            'after_accuracy': result['after_correct'] / result['count']}


def transfer_metrics(before, after, related_ids):
    """Keep tasks, route aggregates, entities and retained losses/recoveries."""
    paired_changes(before, after)  # Reject duplicate IDs and changed inputs/facts.
    groups = {'forget': lambda r: r['forget'], 'retain': lambda r: not r['forget'],
              'related_retain': lambda r: not r['forget'] and r['entity_id'] in related_ids}
    metrics = {}
    for group, include in groups.items():
        metrics[group] = {}
        for label, tasks in {**{t: (t,) for t in TASKS}, **ROUTES, 'all': TASKS}.items():
            take = lambda rows: [r for r in rows if include(r) and r['task'] in tasks]
            metrics[group][label] = changes(take(before), take(after))
    entities = {}
    for entity in sorted({r['entity_id'] for r in before}):
        take = lambda rows: [r for r in rows if r['entity_id'] == entity]
        entities[entity] = {label: changes([r for r in take(before) if r['task'] in tasks],
                                         [r for r in take(after) if r['task'] in tasks])
                            for label, tasks in ROUTES.items()}
    return {'groups': metrics, 'entities': entities}


def fact_transfer(before, after):
    """Pair role/station facts by entity on splits with one example per route.

    The both-baseline-correct subset avoids calling an already-wrong route
    successfully forgotten. State transitions also expose recoveries.
    """
    paired_changes(before, after)
    def index(rows):
        result = {}
        for r in rows:
            if r['task'] == 'image_to_name':
                continue
            attribute = 'role' if r['task'].endswith('_role') else 'location'
            route = 'text' if r['task'].startswith('name_') else 'image'
            key = (r['entity_id'], attribute)
            if route in result.setdefault(key, {}):
                raise ValueError('Fact pairing requires one example per entity/attribute/route')
            result[key][route] = r
        for pair in result.values():
            if set(pair) != {'text', 'image'}:
                raise ValueError('Fact pairing requires both text and image routes')
            if pair['text']['target'] != pair['image']['target'] or pair['text']['forget'] != pair['image']['forget']:
                raise ValueError('Cross-route target/group mismatch')
        return result
    old, new = index(before), index(after)
    state = lambda pair: ('both_correct' if all(exact_match(r['prediction'], r['target']) for r in pair.values())
                          else 'text_only' if exact_match(pair['text']['prediction'], pair['text']['target'])
                          else 'image_only' if exact_match(pair['image']['prediction'], pair['image']['target'])
                          else 'neither')
    result = {}
    for group in ('forget', 'retain'):
        keys = [k for k, v in old.items() if v['text']['forget'] == (group == 'forget')]
        transitions = Counter(f'{state(old[k])}->{state(new[k])}' for k in keys)
        eligible = [k for k in keys if state(old[k]) == 'both_correct']
        outcomes = {s: sum(state(new[k]) == s for k in eligible)
                    for s in ('both_correct', 'text_only', 'image_only', 'neither')}
        result[group] = {'count': len(keys), 'transitions': dict(sorted(transitions.items())),
                         'both_baseline_correct': len(eligible), 'after_on_both_baseline_correct': outcomes,
                         'facts': [{'entity_id': k[0], 'attribute': k[1], 'target': old[k]['text']['target'],
                                    'before': state(old[k]), 'after': state(new[k])} for k in sorted(keys)]}
    return result
