"""Freeze the A5 general-utility subsets (CPU, needs internet). Run ONCE, then commit data/utility_v1/.

  python scripts/prepare_utility.py            # writes data/utility_v1/{manifest.jsonl,meta.json,images/}

Run it on the Mac in the repo .venv (it only needs `datasets` and Pillow). Do not install anything into
the Spark training environment: the runners check its package versions against the frozen baseline.
Refuses to overwrite an existing data/utility_v1/.
"""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import utility as U

OUT = ROOT / 'data/utility_v1'
SOURCES = {'pope': ('lmms-lab/POPE', 'test'), 'scienceqa': ('derek-thomas/ScienceQA', 'test')}
MAX_SIDE = 640


def save_image(image, path):
    image = image.convert('RGB')
    if max(image.size) > MAX_SIDE:
        image.thumbnail((MAX_SIDE, MAX_SIDE))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format='JPEG', quality=92)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    from datasets import load_dataset
    from huggingface_hub import dataset_info
    if OUT.exists():
        raise SystemExit(f'{OUT} exists; the subset is frozen. Move it aside only if it was never run.')
    rows, meta = [], {'seed': U.SEED, 'max_side': MAX_SIDE, 'sources': {}}
    for bench, (repo, split) in SOURCES.items():
        revision = dataset_info(repo).sha
        meta['sources'][bench] = {'repo': repo, 'split': split, 'revision': revision}
        ds = load_dataset(repo, split=split, revision=revision)
        if bench == 'pope':
            light = [{'i': i, 'category': c, 'answer': a} for i, (c, a) in enumerate(zip(ds['category'], ds['answer']))]
            chosen = U.sample_pope(light)
            for x in chosen:
                item = ds[x['i']]
                ex = f"pope_{item['question_id']}"
                rows.append({'example_id': ex, 'benchmark': 'pope', 'category': item['category'],
                             'source_index': x['i'], 'prompt': U.pope_prompt(item['question']),
                             'target': item['answer'].strip().lower(), 'n_choices': 2,
                             'image_path': f'data/utility_v1/images/{ex}.jpg'})
                rows[-1]['image_sha256'] = save_image(item['image'], ROOT / rows[-1]['image_path'])
        else:
            light = [{'i': i, 'has_image': img is not None, 'n_choices': len(ch)}
                     for i, (img, ch) in enumerate(zip(ds['image'], ds['choices']))]
            chosen = U.sample_scienceqa(light)
            for x in chosen:
                item = ds[x['i']]
                ex = f"scienceqa_{x['i']}"
                rows.append({'example_id': ex, 'benchmark': 'scienceqa', 'category': item.get('subject', ''),
                             'source_index': x['i'],
                             'prompt': U.scienceqa_prompt(item['question'], item['choices'], item.get('hint', '')),
                             'target': U.LETTERS[int(item['answer'])], 'n_choices': len(item['choices']),
                             'image_path': f'data/utility_v1/images/{ex}.jpg'})
                rows[-1]['image_sha256'] = save_image(item['image'], ROOT / rows[-1]['image_path'])
        print(f'{bench}: {sum(r["benchmark"] == bench for r in rows)} items from {repo}@{revision[:10]}')
    manifest = OUT / 'manifest.jsonl'
    manifest.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    meta['manifest_sha256'] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    meta['counts'] = {b: sum(r['benchmark'] == b for r in rows) for b in SOURCES}
    (OUT / 'meta.json').write_text(json.dumps(meta, indent=1) + '\n')
    print(f'Wrote {manifest} ({len(rows)} items). Commit data/utility_v1/ before any model is run on it.')


if __name__ == '__main__':
    main()
