"""Freeze the five cross-fitted forget folds for robots_v3. CPU only; no GPU or model."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true',
                        help='verify existing files against a deterministic rebuild; write nothing')
    args = parser.parse_args()
    output = folds.build_all(ROOT)
    policy = json.loads(output[f'{folds.OUT_DIR}/fold_policy.json'])
    if args.check:
        stale = [p for p, t in output.items() if not (ROOT / p).is_file() or (ROOT / p).read_text() != t]
        if stale:
            raise SystemExit('Fold files missing or different:\n' + '\n'.join(stale))
        print('Fold files match a deterministic rebuild.')
    else:
        written = folds.write_all(output, ROOT)
        print(f'Wrote {written} new files; existing identical files were left untouched.')
    print(json.dumps({'seed': policy['fold_seed'], 'candidate_groups': policy['candidate_groups'],
                      'candidate_partitions': policy['candidate_partitions'],
                      'chosen_partition_index': policy['chosen_partition_index'],
                      'folds': {str(f['fold']): f['forget_entity_ids'] for f in policy['folds']}}, indent=2))


if __name__ == '__main__':
    main()
