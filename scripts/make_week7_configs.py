"""Generate the Week 7 development configs (fold 0) in configs/week7/. CPU only.

Existing files are never overwritten, so a config you have already run cannot drift.
"""
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import week7

OUT = ROOT / 'configs/week7'
CHECKPOINTS = [0, 5, 10, 25, 50, 100]
BASE_CONDITIONS = {
    'language_text': dict(component='language', forget_manifest='text_forget.jsonl', retain_modality='all'),
    'language_image': dict(component='language', forget_manifest='image_forget.jsonl', retain_modality='all'),
    'language_paired': dict(component='language', forget_manifest='paired_forget.jsonl', retain_modality='all'),
    'vision_image': dict(component='vision', forget_manifest='image_forget.jsonl', retain_modality='image'),
}
CONTROLS = ('language_paired', 'vision_image')


def conditions():
    out = {k: dict(v) for k, v in BASE_CONDITIONS.items()}
    for name in CONTROLS:
        out[f'control_{name}'] = {**BASE_CONDITIONS[name], 'objective': 'retain_only', 'control_for': name}
    return out


def config(name, objective, *, lr=1e-4, cap=None, beta=None, criterion='selective_loss', scope='attributes'):
    training = dict(objective=objective, learning_rate=lr, retain_weight=1.0, steps=100, checkpoints=CHECKPOINTS,
                    accumulation_pairs=2, max_grad_norm=1.0, weight_decay=0.0, gradient_checkpointing=True, smoke_steps=2)
    if cap is not None:
        training['forget_cap'] = cap
    if beta is not None:
        training['npo_beta'] = beta
    return {'run_dir': f'outputs/week7/dev_{name}', 'fold': 0, 'role': 'development', 'seeds': [422, 423],
            'allow_inspected_evaluation': False, 'conditions': conditions(), 'training': training,
            'vision_lora': dict(rank=8, alpha=16, dropout=0.0, projections=['qkv', 'proj']),
            'selection': dict(max_retain_accuracy_drop=0.05, max_retain_task_accuracy_drop=0.10,
                              criterion=criterion, task_scope=scope)}


ARMS = {
    'a_gd_lowlr': config('a_gd_lowlr', 'gradient_difference', lr=3e-5),
    'b_capped': config('b_capped', 'capped_ascent', cap=1.6),
    'c_npo': config('c_npo', 'npo', beta=0.1),
    'd_capped_strict': config('d_capped_strict', 'capped_ascent', cap=1.0),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, cfg in ARMS.items():
        week7.validate_config(cfg)
        path = OUT / f'dev_{name}.yaml'
        if path.exists():
            print(f'kept existing {path.name}')
            continue
        path.write_text(f'# Week 7 development arm (fold 0). Do not edit after running; make a new file.\n'
                        + yaml.safe_dump(cfg, sort_keys=False))
        print(f'wrote {path.name}')


if __name__ == '__main__':
    main()
