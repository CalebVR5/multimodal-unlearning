"""Validate the frozen fold manifests; optionally write baseline-correct coverage per fold."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import folds


def coverage_table(coverage):
    lines = ['# Baseline coverage per fold (frozen Week 4 predictions)', '',
             'Attribute accuracy is over the four attribute tasks. Image-to-name is reported separately.',
             f'Acquisition floor: {coverage["acquisition_floor"]:.0%} of forget and retained validation attributes, per seed.', '',
             '| Fold | Role | Seed | Forget attrs (val) | Retain attrs (val) | Floor | Forget text / image correct (val) | Forget text / image correct (eval) |',
             '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for fold, item in coverage['folds'].items():
        for seed in folds.SEEDS:
            v, e = item['cells'][f'validation/seed_{seed}'], item['cells'][f'eval/seed_{seed}']
            frac = lambda x: f'{x[0]}/{x[1]}'
            lines.append(f'| {fold} | {item["role"]} | {seed} | {frac(v["forget"]["attributes"])} | '
                         f'{frac(v["retain"]["attributes"])} | {"pass" if v["meets_acquisition_floor"] else "FAIL"} | '
                         f'{frac(v["forget"]["text_attributes"])} / {frac(v["forget"]["image_attributes"])} | '
                         f'{frac(e["forget"]["text_attributes"])} / {frac(e["forget"]["image_attributes"])} |')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-images', action='store_true', help='skip image-file existence checks')
    parser.add_argument('--coverage', action='store_true',
                        help='also write baseline coverage to outputs/week6/folds_v3/')
    args = parser.parse_args()
    problems, report = folds.validate(ROOT, check_images=not args.no_images)
    print(json.dumps(report, indent=2))
    if problems:
        raise SystemExit('FOLD VALIDATION FAILED:\n' + '\n'.join(problems))
    print('Fold validation passed: partition, labels, fold-0 equivalence, checksums, images and robustness coverage.')
    if args.coverage:
        coverage = folds.baseline_coverage(ROOT)
        out = ROOT / 'outputs/week6/folds_v3'
        out.mkdir(parents=True, exist_ok=True)
        (out / 'baseline_coverage.json').write_text(json.dumps(coverage, indent=2) + '\n')
        table = coverage_table(coverage)
        (out / 'baseline_coverage.md').write_text(table)
        print(table)


if __name__ == '__main__':
    main()
