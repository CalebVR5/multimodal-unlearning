"""Gate 2: freeze the confirmatory configs (folds 1-4) and runner code. CPU only.

Pass --from-dev <dev config>: its training/selection/vision_lora blocks and conditions are copied
into one config per confirmatory fold. Writes configs/week7/FROZEN.json; refuses to overwrite it.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
import week7
import run_week7


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-dev', type=Path, required=True)
    parser.add_argument('--tag', required=True, help='short name for the run directories, e.g. capped')
    args = parser.parse_args()
    frozen_path = ROOT / week7.FROZEN_FILE
    if frozen_path.exists():
        raise SystemExit('FROZEN.json already exists; Gate 2 is one-way.')
    dev = yaml.safe_load(args.from_dev.read_text())
    week7.validate_config(dev)
    configs = {}
    for fold in (1, 2, 3, 4):
        cfg = copy.deepcopy(dev)
        cfg.update(fold=fold, role='confirmatory', run_dir=f'outputs/week7/confirm_{args.tag}_fold{fold}')
        cfg['allow_inspected_evaluation'] = False
        week7.validate_config(cfg)
        path = ROOT / f'configs/week7/confirm_{args.tag}_fold{fold}.yaml'
        if path.exists():
            raise SystemExit(f'{path.name} exists')
        path.write_text('# FROZEN at Gate 2. Do not edit.\n' + yaml.safe_dump(cfg, sort_keys=False))
        configs[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    frozen_path.write_text(json.dumps({'configs': configs, 'code_sha256': run_week7.code_hashes(),
                                       'source_dev_config': str(args.from_dev)}, indent=2))
    print('Froze', *configs, sep='\n  ')


if __name__ == '__main__':
    main()
