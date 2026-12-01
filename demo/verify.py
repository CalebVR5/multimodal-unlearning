"""Check that this machine reproduces the answers recorded on the DGX Spark, before you record the demo.

    python demo/verify.py            # forget robots, all audit models + relearning checkpoints (~120-300 answers)
    python demo/verify.py --quick    # Luma only

Different hardware (Apple MPS vs NVIDIA CUDA) can change a borderline greedy token. A few differences are
expected and worth knowing about; they are listed so you never get surprised on camera.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as E


def recorded_audit(model_label):
    root = E.ROOT / f'outputs/week8/confirm_fold{E.FOLD}/heldout'
    lt = E.strong_step('language_text')
    paths = {
        'Acquired': E.ROOT / f'outputs/week4/robots_v3_pilot/seed_{E.SEED}/eval.jsonl',
        'Forgot via TEXT': root / f'language_text/step_{lt}/seed_{E.SEED}/eval.jsonl',
        'Forgot via IMAGE': root / f"language_image/step_{E.strong_step('language_image')}/seed_{E.SEED}/eval.jsonl",
        'Forgot via TEXT+IMAGE': root / f"language_paired/step_{E.strong_step('language_paired')}/seed_{E.SEED}/eval.jsonl",
        'Forgot via VISION adapter': root / f"vision_image/step_{E.strong_step('vision_image')}/seed_{E.SEED}/eval.jsonl",
        'Retain-only control': root / f'control_language_paired/step_{lt}/seed_{E.SEED}/eval.jsonl',
    }
    return {r['example_id']: r['prediction'] for r in E.read_jsonl(paths[model_label])}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--quick', action='store_true')
    p.add_argument('--device', default='auto')
    p.add_argument('--dtype', default='bfloat16')
    args = p.parse_args()
    engine = E.Engine(device=args.device, dtype=args.dtype).load()
    forget = E.plan()['forget_entity_ids'][:1 if args.quick else None]
    rows = [r for e in forget for r in E.questions(e)]
    total = same = 0
    diffs = []

    def check(where, adapters, row, expected):
        nonlocal total, same
        got = engine.ask_row(adapters, row).text
        total += 1
        if got == expected:
            same += 1
        else:
            diffs.append(f"{where:<48} {row['example_id']:<42} Spark={expected!r:<14} here={got!r}")

    for m in E.audit_models():
        ref = recorded_audit(m.label)
        for r in rows:
            check(m.label, m.adapters, r, ref[r['example_id']])
        print(f'audit  {m.label:<28} done ({same}/{total} matching so far)', flush=True)

    for key, s in E.SCENARIOS.items():
        measured = [r for r in rows if r['task'] in s['measure_tasks']]
        for _, arm in s['arms']:
            if not E.relearn_available(arm):
                print(f'relearn {arm}: no checkpoints yet, skipped')
                continue
            for step in E.RELEARN_STEPS:
                # Expected = what this exact checkpoint answered when it was saved (forget_eval.jsonl).
                # Week 8's own recordings differ in 17/700 answers (nondeterministic image-batch training).
                saved = E.relearn_dir(arm, step) / 'forget_eval.jsonl'
                ref = {x['example_id']: x['prediction'] for x in E.read_jsonl(saved)}
                for r in measured:
                    check(f'{arm} step {step}', [f'r:{arm}:{step}'] + s['extra'], r, ref[r['example_id']])
            print(f'relearn {arm:<50} done ({same}/{total})', flush=True)

    print(f'\n{same}/{total} answers identical to the Spark recordings.')
    if diffs:
        print('Differences (check none of these are on your demo path):')
        print('\n'.join('  ' + d for d in diffs))


if __name__ == '__main__':
    main()
