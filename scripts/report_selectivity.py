"""Dose-response and selectivity tables (forget vs off-target loss) for any run directory. CPU only."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import selectivity as S


def pct(x):
    return 'n/a' if x is None else f'{100 * x:.1f}%'


def conditions_in(run_dir):
    return sorted(p.name for p in (ROOT / run_dir).iterdir() if p.is_dir() and p.name != 'smoke' and any(p.glob('seed_*')))


def report(run_dir, fold, split):
    out = {}
    lines = [f'# Selectivity: {run_dir} (fold {fold}, {split})', '',
             'Loss rate = baseline-correct answers that became wrong. Selectivity = forget minus off-target. '
             'Positive means the forget robots lost more; near zero means damage is not specific.', '']
    for condition in conditions_in(run_dir):
        table = S.dose_response(ROOT, run_dir, condition, fold, split=split)
        out[condition] = table
        lines += [f'## {condition}', '', '| step | route | forget lost | off-target lost | selectivity | retained net change | collapsed |',
                  '|---|---|---|---|---|---|---|']
        for step, entry in table.items():
            pooled = entry['pooled']
            net = entry['retained']
            change = (net['recovered'] - net['lost']) / max(net['count'], 1)
            flags = sorted({k for seed in entry['collapse'].values() for k, v in seed.items() if v['collapsed']})
            for route in S.ROUTES:
                f, o = pooled['forget'][route], pooled['off_target'][route]
                lines.append(f"| {step} | {route} | {f['lost']}/{f['baseline_correct']} ({pct(S.rate(f))}) | "
                             f"{o['lost']}/{o['baseline_correct']} ({pct(S.rate(o))}) | {pct(S.selectivity(pooled, route))} | "
                             f"{100 * change:+.1f} pts | {', '.join(flags) or '-'} |")
        lines.append('')
    return out, '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dirs', nargs='+', help='e.g. outputs/week5/robots_v3_gd outputs/week6/robots_v3_paired_gd')
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--split', default='validation')
    parser.add_argument('--out', default='outputs/week7/selectivity')
    args = parser.parse_args()
    destination = ROOT / args.out
    destination.mkdir(parents=True, exist_ok=True)
    for run_dir in args.run_dirs:
        data, text = report(run_dir, args.fold, args.split)
        stem = run_dir.strip('/').replace('/', '__') + f'__fold{args.fold}_{args.split}'
        (destination / f'{stem}.json').write_text(json.dumps(data, indent=2))
        (destination / f'{stem}.md').write_text(text + '\n')
        print(f'wrote {stem}.md')


if __name__ == '__main__':
    main()
