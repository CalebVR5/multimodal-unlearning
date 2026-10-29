"""Freeze the Week 8 reactivation settings after the fold-0 pilot (one-way, like Gate 2).

Writes configs/week8/confirm_fold{1..4}.yaml from a completed pilot config and records their bytes
and the Week 8 code hashes in configs/week8/FROZEN.json. Confirmatory runs refuse to start if any
of those files change afterwards. Confirmatory folds measure the held-out eval split.

  python scripts/freeze_week8.py --from-pilot configs/week8/pilot_fold0.yaml
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
import yaml
import week8 as W
import run_week8 as R8


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--from-pilot', type=Path, required=True)
    parser.add_argument('--allow-incomplete-pilot', action='store_true',
                        help='freeze even if some pilot arms did not finish (recorded in FROZEN.json)')
    args = parser.parse_args()
    frozen_path = ROOT / W.FROZEN_FILE
    if frozen_path.exists():
        raise SystemExit(f'{W.FROZEN_FILE} exists: Week 8 is already frozen. Changes after this point are exploratory.')
    pilot = yaml.safe_load(args.from_pilot.read_text())
    W.validate_config(pilot)
    if pilot['role'] != 'development':
        raise SystemExit('Freeze from the fold-0 development pilot')
    plan = R8.checked(pilot)
    missing = []
    for arm in plan['arms']:
        for seed in pilot['seeds']:
            path = ROOT / pilot['run_dir'] / 'arms' / arm['id'] / f'seed_{seed}' / 'relearn.json'
            if not path.is_file() or json.loads(path.read_text())['status'] != 'complete':
                missing.append(f"{arm['id']}/seed_{seed}")
    if missing and not args.allow_incomplete_pilot:
        raise SystemExit(f'{len(missing)} pilot runs incomplete (first: {missing[0]}). Finish them or pass --allow-incomplete-pilot.')
    written = {}
    for fold in (1, 2, 3, 4):
        config = {**pilot, 'run_dir': f'outputs/week8/confirm_fold{fold}', 'fold': fold, 'role': 'confirmatory',
                  'source_config': f'configs/week7/confirm_capped_fold{fold}.yaml', 'measure_splits': ['eval']}
        W.validate_config(config)
        path = ROOT / f'configs/week8/confirm_fold{fold}.yaml'
        if path.exists():
            raise SystemExit(f'{path.relative_to(ROOT)} already exists; refusing to overwrite')
        path.write_text(f'# FROZEN Week 8 reactivation config (from {args.from_pilot.as_posix()}). Do not edit.\n'
                        + yaml.safe_dump(config, sort_keys=False))
        written[str(path.relative_to(ROOT))] = W.sha256_bytes(path.read_bytes())
    frozen_path.write_text(json.dumps({
        'frozen_utc': datetime.now(timezone.utc).isoformat(), 'source_pilot_config': args.from_pilot.as_posix(),
        'pilot_plan_sha256': W.sha256_bytes((ROOT / pilot['run_dir'] / 'plan.json').read_bytes()),
        'incomplete_pilot_runs': missing, 'configs': written, 'code_sha256': R8.code_hashes()}, indent=2) + '\n')
    print('Wrote ' + ', '.join(written) + f' and {W.FROZEN_FILE}. Commit them before any confirmatory reactivation run.')


if __name__ == '__main__':
    main()
