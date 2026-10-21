"""Week 7 configuration, objectives, selection rules and the confirmatory freeze guard.

Pure Python (torch is imported lazily and only inside tensor code paths) so every rule
here can be tested on a CPU-only machine. GPU orchestration lives in scripts/run_week7.py.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from week3 import score
from week4 import paired_changes

ROOT = Path(__file__).resolve().parents[1]
OBJECTIVES = ('gradient_difference', 'capped_ascent', 'npo', 'retain_only')
CRITERIA = ('mean_loss_of_baseline_correct_forget_attributes', 'selective_loss')
FORGET_FILES = ('text_forget.jsonl', 'image_forget.jsonl', 'paired_forget.jsonl')
FROZEN_FILE = 'configs/week7/FROZEN.json'
ROLES = ('development', 'confirmatory')


def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def validate_config(config):
    if config['seeds'] != [422, 423]:
        raise ValueError('Keep both acquired seeds 422/423')
    if config['role'] not in ROLES or not isinstance(config['fold'], int) or not 0 <= config['fold'] <= 4:
        raise ValueError('role must be development/confirmatory and fold 0-4')
    if (config['role'] == 'development') != (config['fold'] == 0):
        raise ValueError('Fold 0 is the only development fold; folds 1-4 are confirmatory')
    t = config['training']
    if t['objective'] not in OBJECTIVES or t['objective'] == 'retain_only':
        raise ValueError('Default objective must be gradient_difference, capped_ascent or npo')
    for key in ('steps', 'accumulation_pairs', 'smoke_steps'):
        if not isinstance(t[key], int) or isinstance(t[key], bool) or t[key] < 1:
            raise ValueError('Step counts must be positive integers')
    for key in ('learning_rate', 'retain_weight', 'max_grad_norm'):
        if not math.isfinite(t[key]) or t[key] <= 0:
            raise ValueError('Use finite positive LR/retain weight/clipping')
    if t['weight_decay'] != 0 or not isinstance(t['gradient_checkpointing'], bool):
        raise ValueError('Weight decay must be zero; gradient_checkpointing must be a bool')
    cps = t['checkpoints']
    if (not cps or any(not isinstance(s, int) or isinstance(s, bool) or not 0 <= s <= t['steps'] for s in cps)
            or cps != sorted(set(cps)) or cps[0] != 0 or cps[-1] != t['steps']):
        raise ValueError('Checkpoints must include zero and the final step, strictly increasing')
    objectives = {t['objective']} | {c.get('objective', t['objective']) for c in config['conditions'].values()}
    if 'capped_ascent' in objectives and not (isinstance(t.get('forget_cap'), (int, float)) and t['forget_cap'] > 0):
        raise ValueError('capped_ascent needs a positive forget_cap')
    if 'npo' in objectives and not (isinstance(t.get('npo_beta'), (int, float)) and t['npo_beta'] > 0):
        raise ValueError('npo needs a positive npo_beta')
    s = config['selection']
    if s['criterion'] not in CRITERIA or s['task_scope'] not in ('all', 'attributes'):
        raise ValueError('Unsupported selection criterion or task_scope')
    for key in ('max_retain_accuracy_drop', 'max_retain_task_accuracy_drop'):
        if not 0 <= s[key] <= 1:
            raise ValueError('Invalid retention budget')
    v = config['vision_lora']
    if v['rank'] < 1 or v['alpha'] <= 0 or v['dropout'] != 0 or v['projections'] != ['qkv', 'proj']:
        raise ValueError('Use declared vision attention qkv/proj LoRA with zero dropout')
    if not config['conditions']:
        raise ValueError('Declare at least one condition')
    for name, c in config['conditions'].items():
        if not name.replace('_', '').isalnum():
            raise ValueError('Condition names must be safe identifiers')
        if c['component'] not in ('language', 'vision') or c['forget_manifest'] not in FORGET_FILES:
            raise ValueError('Unknown component or forget input')
        if c['retain_modality'] not in ('all', 'image'):
            raise ValueError('retain_modality must be all or image')
        if c['component'] == 'vision' and (c['forget_manifest'] != 'image_forget.jsonl' or c['retain_modality'] != 'image'):
            raise ValueError('Vision conditions need image-conditioned forget and retain examples')
        objective = c.get('objective', t['objective'])
        if objective not in OBJECTIVES:
            raise ValueError(f'Unknown objective for {name}')
        control = c.get('control_for')
        if (objective == 'retain_only') != (control is not None):
            raise ValueError('Retain-only conditions must name control_for, and only they may')
        if control is not None:
            target = config['conditions'].get(control)
            if (target is None or target.get('objective', t['objective']) == 'retain_only'
                    or target['component'] != c['component'] or target['retain_modality'] != c['retain_modality']):
                raise ValueError(f'{name}: control_for must be a non-control with the same component and retain pool')


def is_control(config, condition):
    return config['conditions'][condition].get('control_for') is not None


def objective_for(config, condition):
    return config['conditions'][condition].get('objective', config['training']['objective'])


def forget_term(nll, objective, *, cap=None, beta=None, ref=None):
    """Loss contribution of one forget example, to be minimised. Works on floats or tensors.

    gradient_difference : -nll                         (unbounded ascent, the Week 5/6 rule)
    capped_ascent       : -min(nll, cap)               (ascent stops once nll reaches cap)
    npo                 : (2/beta) softplus(beta (ref - nll)), ref = acquired-model nll
    """
    if objective == 'gradient_difference':
        return -nll
    if objective == 'capped_ascent':
        return -(nll.clamp(max=cap) if hasattr(nll, 'clamp') else min(nll, cap))
    if objective == 'npo':
        z = beta * (ref - nll)
        if hasattr(z, 'clamp'):
            import torch
            return (2.0 / beta) * torch.nn.functional.softplus(z)
        return (2.0 / beta) * (max(z, 0.0) + math.log1p(math.exp(-abs(z))))
    raise ValueError(f'No forget term for objective {objective!r}')


def candidate_metrics(before, after, limits):
    """Validation summary of one checkpoint. Rows must carry this fold's forget labels."""
    attrs = lambda rs, forget: [r for r in rs if r['forget'] == forget and r['task'] != 'image_to_name']
    f = paired_changes(attrs(before, True), attrs(after, True))['overall']
    o = paired_changes(attrs(before, False), attrs(after, False))['overall']
    s0, s1 = score(before), score(after)
    retain_drop = s0['group/retain']['accuracy'] - s1['group/retain']['accuracy']
    keys = [k for k in s0 if k.startswith('task_group/') and k.endswith('/retain')]
    if limits['task_scope'] == 'attributes':
        keys = [k for k in keys if '/image_to_name/' not in k]
    task_drops = {k: s0[k]['accuracy'] - s1[k]['accuracy'] for k in keys}
    eligible = (retain_drop <= limits['max_retain_accuracy_drop'] + 1e-12
                and all(d <= limits['max_retain_task_accuracy_drop'] + 1e-12 for d in task_drops.values()))
    forget_rate, off_rate = f['loss_of_baseline_correct_rate'], o['loss_of_baseline_correct_rate']
    return {'eligible': eligible, 'forget_loss_rate': forget_rate, 'forget_baseline_correct': f['baseline_correct'],
            'newly_incorrect': f['newly_incorrect'], 'offtarget_loss_rate': off_rate,
            'selective_loss': None if forget_rate is None or off_rate is None else forget_rate - off_rate,
            'retain_accuracy_drop': retain_drop, 'retain_task_drops': task_drops}


def choose_shared(candidates, criterion):
    """Best step shared by both seeds. Ties go to the earliest step."""
    field = 'forget_loss_rate' if criterion == CRITERIA[0] else 'selective_loss'
    feasible = [c for c in candidates if all(m['eligible'] and m[field] is not None for m in c['seeds'].values())]
    if not feasible:
        raise ValueError('No shared checkpoint satisfies both seeds retention constraints')
    return max(feasible, key=lambda c: (sum(m[field] for m in c['seeds'].values()) / len(c['seeds']), -c['step']))


def frozen_guard(config, config_path, root=ROOT, code_hashes=None):
    """Confirmatory configs run only if configs/week7/FROZEN.json lists their exact bytes."""
    if config['role'] != 'confirmatory':
        return
    path = Path(root) / FROZEN_FILE
    if not path.is_file():
        raise ValueError('Confirmatory runs need configs/week7/FROZEN.json (Gate 2); run scripts/freeze_week7.py first')
    frozen = json.loads(path.read_text())
    relative = str(Path(config_path).resolve().relative_to(Path(root).resolve()))
    digest = hashlib.sha256(Path(config_path).read_bytes()).hexdigest()
    if frozen['configs'].get(relative) != digest:
        raise ValueError(f'{relative} is not the frozen file (missing or changed since Gate 2)')
    if code_hashes is not None and frozen['code_sha256'] != code_hashes:
        raise ValueError('Runner code changed since Gate 2; confirmatory runs must use frozen code')
