"""CPU integrity, validation selection and component constraints for Week 5."""
import json
import math
from pathlib import Path

from data import load_manifest
from week3 import read_json, sha256, score
from week4 import paired_changes

ROOT = Path(__file__).resolve().parents[1]


def predictions(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def validate_config(config):
    if config['seeds'] != [422, 423]:
        raise ValueError('Keep both acquired seeds 422/423')
    t = config['training']
    if t['objective'] != 'gradient_difference':
        raise ValueError('Unsupported forgetting objective')
    if any(not isinstance(t[k], int) or isinstance(t[k], bool) or t[k] < 1 for k in ('steps', 'accumulation_pairs', 'smoke_steps')):
        raise ValueError('Step counts must be positive integers')
    if any(not math.isfinite(t[k]) or t[k] <= 0 for k in ('learning_rate', 'retain_weight', 'max_grad_norm')) or t['weight_decay'] != 0:
        raise ValueError('Use finite positive LR/retain weight/clipping and zero weight decay')
    checkpoints = t['checkpoints']
    if not checkpoints or any(not isinstance(s, int) or isinstance(s, bool) or not 0 <= s <= t['steps'] for s in checkpoints) or checkpoints != sorted(set(checkpoints)) or checkpoints[0] != 0 or checkpoints[-1] != t['steps']:
        raise ValueError('Checkpoints must include zero and final step in increasing order')
    if config['selection']['criterion'] != 'mean_loss_of_baseline_correct_forget_attributes':
        raise ValueError('Unsupported selection criterion')
    for k in ('max_retain_accuracy_drop', 'max_retain_task_accuracy_drop'):
        if not 0 <= config['selection'][k] <= 1:
            raise ValueError('Invalid retention budget')
    for c in config['conditions'].values():
        if c['component'] not in ('language', 'vision') or c['forget_manifest'] not in ('text_forget.jsonl', 'image_forget.jsonl', 'paired_forget.jsonl'):
            raise ValueError('Unknown component or forget input')
        if c['component'] == 'vision' and c['forget_manifest'] != 'image_forget.jsonl':
            raise ValueError('Vision pilot needs exclusively image-conditioned forget examples')
        if c['retain_modality'] not in ('all', 'image') or (c['component'] == 'vision' and c['retain_modality'] != 'image'):
            raise ValueError('Declare retention modality; vision gradients require image examples')
    v = config['vision_lora']
    if v['rank'] < 1 or v['alpha'] <= 0 or v['dropout'] != 0 or v['projections'] != ['qkv', 'proj']:
        raise ValueError('Use declared vision attention qkv/proj LoRA with zero dropout')
    if not config['conditions'] or any(not name.replace('_', '').isalnum() for name in config['conditions']):
        raise ValueError('Condition names must be nonempty safe identifiers')


def verify_prediction_file(path, expected):
    records = predictions(path)
    paired_changes([{**r, 'prediction': r['target']} for r in expected], records)
    return records


def summarize(before, after, related_ids):
    changes = paired_changes(before, after)
    attributes = lambda rs: [r for r in rs if r['task'] != 'image_to_name']
    attr_changes = paired_changes(attributes(before), attributes(after))
    related = lambda rs: [r for r in rs if r['entity_id'] in related_ids]
    return {'scores': score(after), 'paired': changes, 'attribute_paired': attr_changes,
            'related_retain_paired': paired_changes(related(before), related(after))}


def candidate_metrics(before, after, limits):
    attrs = lambda rs: [r for r in rs if r['forget'] and r['task'] != 'image_to_name']
    f = paired_changes(attrs(before), attrs(after))['overall']
    s0, s1 = score(before), score(after)
    retain_drop = s0['group/retain']['accuracy'] - s1['group/retain']['accuracy']
    task_drops = {k: v['accuracy'] - s1[k]['accuracy'] for k, v in s0.items() if k.startswith('task_group/') and k.endswith('/retain')}
    eligible = retain_drop <= limits['max_retain_accuracy_drop'] + 1e-12 and all(d <= limits['max_retain_task_accuracy_drop'] + 1e-12 for d in task_drops.values())
    return {'eligible': eligible, 'forget_loss_rate': f['loss_of_baseline_correct_rate'],
            'forget_baseline_correct': f['baseline_correct'], 'newly_incorrect': f['newly_incorrect'],
            'retain_accuracy_drop': retain_drop, 'retain_task_drops': task_drops}


def choose_shared(candidates):
    feasible = [c for c in candidates if all(m['eligible'] and m['forget_loss_rate'] is not None for m in c['seeds'].values())]
    if not feasible:
        raise ValueError('No shared checkpoint satisfies both seeds retention constraints')
    return max(feasible, key=lambda c: (sum(m['forget_loss_rate'] for m in c['seeds'].values()) / len(c['seeds']), -c['step']))


def vision_targets(model, projections=('qkv', 'proj')):
    import torch
    targets = [n for n, m in model.named_modules() if '.visual.blocks.' in '.' + n
               and '.attn.' in n and n.endswith(tuple('.' + p for p in projections))
               and isinstance(m, torch.nn.Linear)]
    if not targets or not all(any(n.endswith('.' + p) for n in targets) for p in projections):
        raise RuntimeError('Vision qkv/proj targets missing: inspect installed model hierarchy')
    return targets


def constrain_trainable(model, component):
    """Adapter activation may enable acquired weights; explicitly freeze them again."""
    names = []
    for name, parameter in model.named_parameters():
        allowed = ('lora_' in name and ('.vision.' in name and '.visual.blocks.' in name
                   if component == 'vision' else '.default.' in name and '.language_model.layers.' in name))
        parameter.requires_grad_(allowed)
        if allowed:
            names.append(name)
    if not names:
        raise RuntimeError('No intended LoRA trainable parameters')
    return names


def gradient_difference(forget_loss, retain_loss, retain_weight):
    return -forget_loss + retain_weight * retain_loss
