"""Write the frozen discriminative-probe manifests (data/probes_v3). CPU only."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import folds
import probes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='compare with a deterministic rebuild; write nothing')
    args = parser.parse_args()
    output = probes.build_all(ROOT)
    if args.check:
        stale = [p for p, t in output.items() if not (ROOT / p).is_file() or (ROOT / p).read_text() != t]
        if stale:
            raise SystemExit('Probe files missing or different:\n' + '\n'.join(stale))
        print('Probe files match a deterministic rebuild.')
        return
    written = folds.write_all(output, ROOT)
    print(f'Wrote {written} new probe files (existing identical files left untouched).')


if __name__ == '__main__':
    main()
