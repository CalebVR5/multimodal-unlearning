"""Package runnable code and frozen robot data; omit food images and model weights."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from week3 import audit


def bundle(output):
    audit('v3')
    files = {ROOT / 'data/SHA256SUMS_v3.txt'}
    for line in (ROOT / 'data/SHA256SUMS_v3.txt').read_text().splitlines():
        _, relative = line.split(maxsplit=1)
        files.add(ROOT / relative)
    # Shared helpers and historical small manifests remain available. Food image
    # audits need the original archive; the robot preflight has no food dependency.
    for directory in ('src', 'scripts', 'tests', 'docs', 'data/robots_v3', 'data/manifests', 'data/week4_robots_v3'):
        files.update(p for p in (ROOT / directory).rglob('*') if p.is_file() and p.suffix in ('.py', '.sh', '.ipynb', '.json', '.jsonl', '.md') and '__pycache__' not in p.parts)
    for name in ('README.md', 'requirements.txt', 'requirements-spark-week3.txt', '.gitignore', 'config.yaml', 'week3.yaml', 'config_robots.yaml', 'week3_robots.yaml', 'week3_robots_long.yaml', 'week4_robots.yaml', 'week5_robots.yaml', 'week6_robots.yaml', 'week6_robots_paired.yaml',
                 'research_proposal.md', 'data/README.md', 'data/entities_v1.json', 'data/related_retained_v1.json',
                 'data/generation_provenance_v1.json', 'data/SHA256SUMS_v1.txt', 'data/SHA256SUMS_v2.txt', 'data/smoke_examples.json',
                 'testing/test_image.jpg', 'testing/text_prompt.txt'):
        path = ROOT / name
        if path.exists():
            files.add(path)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    temporary = output.with_name(output.name + '.tmp')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as handle:
        for path in sorted(files):
            handle.write(path, arcname='multimodal-unlearning/' + str(path.relative_to(ROOT)))
        handle.writestr('multimodal-unlearning/LAB_BUNDLE_SHA256.json', json.dumps(manifest, indent=2) + '\n')
    temporary.replace(output)
    return {'archive': str(output.resolve()), 'files': len(files), 'size_mib': round(output.stat().st_size / 1024**2, 2)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/lab_bundles/robots_v3_lab.zip')
    args = parser.parse_args()
    print(json.dumps(bundle(args.output), indent=2))
