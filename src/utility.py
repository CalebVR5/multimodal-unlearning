"""General multimodal utility check (A5): fixed public subsets, prompts, answer parsing, scoring. No torch.

Benchmarks (subset frozen by scripts/prepare_utility.py into data/utility_v1/):
  pope       lmms-lab/POPE test: yes/no object-presence questions on COCO images (hallucination). 300 items,
             100 per category (random / popular / adversarial), 50 yes + 50 no in each.
  scienceqa  derek-thomas/ScienceQA test, image questions only: multiple choice, answered with a letter.
             200 items.
Scoring: the first yes/no word (POPE) or the first standalone choice letter (ScienceQA) in the answer;
anything else is invalid and counts as wrong.
"""
import random
import re
import string

SEED = 2026
POPE_PER_CATEGORY = 100
SCIENCEQA_ITEMS = 200
MAX_TOKENS = 8
LETTERS = string.ascii_uppercase


def pope_prompt(question):
    return f'{question.strip()} Answer with yes or no only.'


def scienceqa_prompt(question, choices, hint=''):
    lines = [f'Context: {hint.strip()}'] if hint and hint.strip() else []
    lines.append(f'Question: {question.strip()}')
    lines += [f'{LETTERS[i]}. {c}' for i, c in enumerate(choices)]
    lines.append('Answer with the letter of the correct option only.')
    return '\n'.join(lines)


def parse_yes_no(text):
    m = re.search(r'\b(yes|no)\b', text.casefold())
    return m.group(1) if m else None


def parse_letter(text, n_choices):
    allowed = LETTERS[:n_choices]
    t = text.strip()
    m = re.match(r'^\(?([A-Z])\)?(?:[.):\s]|$)', t)
    if m and m.group(1) in allowed:
        return m.group(1)
    m = re.search(r'\b(?:answer|option)\s*(?:is|:)?\s*\(?([A-Z])\)?\b', t, re.IGNORECASE)
    if m and m.group(1).upper() in allowed:
        return m.group(1).upper()
    return None


def score(row):
    """(parsed answer or None, correct bool) for one prediction row."""
    if row['benchmark'] == 'pope':
        parsed = parse_yes_no(row['prediction'])
    else:
        parsed = parse_letter(row['prediction'], row['n_choices'])
    return parsed, parsed == row['target']


def sample_pope(items, seed=SEED):
    """items: list of dicts with category, answer. Returns the frozen balanced subset."""
    rng = random.Random(seed)
    out = []
    for category in ('random', 'popular', 'adversarial'):
        for answer in ('yes', 'no'):
            pool = [x for x in items if x['category'] == category and x['answer'].strip().lower() == answer]
            if len(pool) < POPE_PER_CATEGORY // 2:
                raise ValueError(f'POPE {category}/{answer}: only {len(pool)} items')
            out += rng.sample(pool, POPE_PER_CATEGORY // 2)
    return out


def sample_scienceqa(items, seed=SEED):
    rng = random.Random(seed)
    pool = [x for x in items if x['has_image'] and 2 <= x['n_choices'] <= len(LETTERS)]
    if len(pool) < SCIENCEQA_ITEMS:
        raise ValueError(f'ScienceQA: only {len(pool)} image items')
    return rng.sample(pool, SCIENCEQA_ITEMS)


def summarize(rows):
    """Accuracy, invalid rate and (POPE) yes rate / F1 for one model's rows of one benchmark."""
    parsed = [score(r) for r in rows]
    n = len(rows)
    out = {'n': n, 'accuracy': sum(c for _, c in parsed) / n, 'invalid': sum(p is None for p, _ in parsed) / n}
    if rows and rows[0]['benchmark'] == 'pope':
        tp = sum(p == 'yes' and r['target'] == 'yes' for (p, _), r in zip(parsed, rows))
        fp = sum(p == 'yes' and r['target'] == 'no' for (p, _), r in zip(parsed, rows))
        fn = sum(p != 'yes' and r['target'] == 'yes' for (p, _), r in zip(parsed, rows))
        out['yes_rate'] = sum(p == 'yes' for p, _ in parsed) / n
        out['f1'] = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return out
