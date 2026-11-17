"""Week 10 (Week B of docs/final_phase_plan.md): report figures F1-F4. CPU only, reads saved analysis outputs.

  python scripts/analyze_week9.py   # first: stats.json must contain 'per_robot' (needed for F4)
  python scripts/make_figures.py    -> outputs/week10/figures/F{1..4}_*.{png,pdf}

F0 example robot card (robot_03, all four variants) with its facts.
F1 transfer-matrix heatmaps (selected vs strong point, eval split): loss rate per row x (group, route).
F2 Week 7 forget loss vs retained-accuracy drop across unlearning steps (4 conditions; controls have no sweep).
F3 recovery curves for the five primary H4 pairs, all four arms (strong point, eval split).
F4 per-robot effects for H1, H2, H3b and the H4 pairs, with bootstrap mean and 95% CI.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/week10/figures'
TM = ROOT / 'outputs/week9/analysis/transfer_matrix.json'
STATS = ROOT / 'outputs/week9/analysis/stats.json'
CURVES = ROOT / 'outputs/week8/analysis/confirmatory_curves.csv'
W7 = ROOT / 'outputs/week7'
CARDS = ROOT / 'data/robots_v3_run02/images'
ENTITIES = ROOT / 'data/robots_v3/frozen_entities.json'
FOLDS = (1, 2, 3, 4)
CONDS = ('language_text', 'language_image', 'language_paired', 'vision_image')
ROWS = CONDS + ('control_language_paired', 'control_vision_image')
ROUTES = ('text', 'image', 'name')
GROUPS = ('forget', 'related', 'other')
OPPOSITE = {'text': 'image', 'image': 'text'}
ARMS = {'unlearned': '#c0392b', 'scratch': '#7f8c8d', 'unrelated': '#2980b9', 'acquired': '#27ae60'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('wrote', name)


def f0(robot='robot_03'):
    if not (CARDS / robot).exists():
        print('skip F0: card images not present (data/robots_v3_run02 is not in git)')
        return
    e = next(x for x in json.load(open(ENTITIES))['entities'] if x['entity_id'] == robot)
    use = ['train (family A)', 'train (family B)', 'validation (family C)', 'held-out eval (family D)']
    fig, axes = plt.subplots(1, 4, figsize=(9, 2.8))
    for i, ax in enumerate(axes):
        ax.imshow(plt.imread(CARDS / robot / f'variant_{i + 1}.png'))
        ax.set_title(f'variant {i + 1}\n{use[i]}', fontsize=8)
        ax.axis('off')
    fig.suptitle(f"{robot}: name = {e['name']}, role = {e['role']}, station = {e['location']}", fontsize=10)
    save(fig, 'F0_example_card')


def f1():
    cells = json.load(open(TM))['cells']
    cols = [(g, r) for g in GROUPS for r in ROUTES]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    for ax, point in zip(axes, ('selected', 'strong')):
        M = np.full((len(ROWS), len(cols)), np.nan)
        for i, row in enumerate(ROWS):
            for j, (g, r) in enumerate(cols):
                c = cells.get(f'{point}/eval/{row}/{r}/{g}')
                if c is not None and c.get('mean') is not None:
                    M[i, j] = 100 * c['mean']
        im = ax.imshow(M, cmap='Reds', vmin=0, vmax=100, aspect='auto')
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f'{M[i, j]:.0f}', ha='center', va='center', fontsize=7,
                            color='white' if M[i, j] > 55 else 'black')
        ax.set_xticks(range(len(cols)), [f'{g}\n{r}' for g, r in cols], fontsize=7)
        ax.set_yticks(range(len(ROWS)), ROWS)
        for x in (2.5, 5.5):
            ax.axvline(x, color='white', lw=2)
        ax.set_title(f'{point} point (held-out eval)')
    fig.colorbar(im, ax=axes, label='loss rate (%)', shrink=0.8)
    save(fig, 'F1_transfer_matrix')


def f2():
    fig, axes = plt.subplots(1, len(CONDS), figsize=(11, 2.8), sharey=True)
    for ax, cond in zip(axes, CONDS):
        acc = defaultdict(lambda: {'forget': [], 'retain': []})
        for f in FOLDS:
            p = W7 / f'confirm_capped_fold{f}/{cond}/selection.json'
            if not p.exists():
                continue
            for cand in json.load(open(p))['candidates']:
                for s in cand['seeds'].values():
                    acc[cand['step']]['forget'].append(100 * s['forget_loss_rate'])
                    acc[cand['step']]['retain'].append(100 * s['retain_accuracy_drop'])
        steps = sorted(acc)
        if not steps:
            ax.set_title(f'{cond}\n(missing)', fontsize=8)
            continue
        ax.plot(steps, [np.mean(acc[s]['forget']) for s in steps], 'o-', color='#c0392b', label='forget loss')
        ax.plot(steps, [np.mean(acc[s]['retain']) for s in steps], 's--', color='#2c3e50', label='retained drop')
        ax.set_xscale('symlog', linthresh=5)
        ax.set_xticks(steps, [str(s) for s in steps], fontsize=7)
        ax.minorticks_off()
        ax.set_title(cond, fontsize=8)
        ax.set_xlabel('unlearning step')
    axes[0].set_ylabel('% (validation, folds 1-4)')
    axes[0].legend(fontsize=7, frameon=False)
    save(fig, 'F2_forget_vs_retain_steps')


def f3():
    rows = [r for r in csv.DictReader(open(CURVES)) if r['point'] == 'strong']
    pairs = sorted({(r['condition'], r['relearn_route']) for r in rows})
    fig, axes = plt.subplots(1, len(pairs), figsize=(3 * len(pairs), 2.8), sharey=True)
    for ax, (cond, route) in zip(np.atleast_1d(axes), pairs):
        for arm, color in ARMS.items():
            pts = sorted((int(r['step']), 100 * float(r['mean_recovery'])) for r in rows
                         if r['condition'] == cond and r['relearn_route'] == route and r['arm'] == arm)
            if pts:
                x, y = zip(*pts)
                ax.plot(x, y, 'o-', ms=3, color=color, label=arm)
        ax.set_xscale('symlog', linthresh=1)
        st = sorted({int(r['step']) for r in rows})
        ax.set_xticks(st, [str(v) for v in st], fontsize=7)
        ax.minorticks_off()
        ax.set_title(f'{cond}\nrelearn {route}, measure {OPPOSITE[route]}', fontsize=8)
        ax.set_xlabel('relearning step')
    np.atleast_1d(axes)[0].set_ylabel('recovered accuracy (%)')
    np.atleast_1d(axes)[0].legend(fontsize=7, frameon=False)
    save(fig, 'F3_recovery_curves')


def f4():
    s = json.load(open(STATS))
    if 'per_robot' not in s:
        sys.exit('stats.json has no per_robot: rerun python scripts/analyze_week9.py first')
    names = list(s['family'])
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(names) + 1))
    rng = np.random.default_rng(0)
    for i, k in enumerate(names):
        v = 100 * np.array(s['per_robot'][k])
        ax.scatter(v, i + rng.uniform(-0.15, 0.15, len(v)), s=10, color='#95a5a6', zorder=2)
        f = s['family'][k]
        ax.errorbar(100 * f['mean'], i, xerr=[[100 * (f['mean'] - f['ci_lo'])], [100 * (f['ci_hi'] - f['mean'])]],
                    fmt='D', color='#c0392b', ms=5, capsize=3, zorder=3)
        ax.text(102, i, f"Holm p={f['p_holm']:.3f}", va='center', fontsize=7)
    ax.axvline(0, color='black', lw=0.8)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(-105, 125)
    ax.set_xlabel('per-robot effect (pts); diamond = mean, bar = 95% bootstrap CI')
    save(fig, 'F4_per_robot_effects')


if __name__ == '__main__':
    for fn in (f0, f1, f2, f3, f4):
        fn()
