"""Model engine for the demo: one base Qwen2.5-VL-3B, many LoRA adapters, switched per question.

Every "model" in the demo is a list of adapter names that are active together on the same base weights:
  acquired               = [acq]                 Week 3 acquisition adapter (epoch 17)
  forgot via text        = [lt]                  Week 7 language-side adapter at the strong point
  forgot via vision      = [acq, vi]             acquisition adapter + Week 7 vision-side adapter
  relearn step k         = [r_<arm>_k] (+ [vi])  adapters saved by demo/make_relearn_checkpoints.py

Answers are produced exactly as in scripts/run_week3.py predict(): image first, then the prompt, chat template,
greedy decoding, 32 new tokens. Results are cached for the session (same adapters + prompt + image -> same
greedy answer), so a second click is instant. Nothing here writes to the repo.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading

# Optional extra packages (gradio, pandas) installed with `pip install --target $DEMO_EXTRA_SITE`.
# Appended LAST so the frozen environment's torch / numpy / Pillow / transformers always win.
if os.environ.get('DEMO_EXTRA_SITE'):
    sys.path.append(os.environ['DEMO_EXTRA_SITE'])
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
FOLD, SEED = 3, 423
RELEARN_STEPS = [0, 1, 2, 4, 8, 16, 32]


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def norm(text):
    return ' '.join(text.strip().lower().rstrip('.').split())


def correct(prediction, target):
    return norm(prediction) == norm(target)


# ------------------------------------------------------------------ what exists on disk

def plan():
    return json.loads((ROOT / f'outputs/week8/confirm_fold{FOLD}/plan.json').read_text())


def strong_step(condition):
    return plan()['points'][condition]['strong']['step']


def w7(condition, step):
    return ROOT / f'outputs/week7/confirm_capped_fold{FOLD}/{condition}/seed_{SEED}/step_{step}'


def relearn_dir(arm, step):
    return ROOT / f'outputs/demo/relearn_fold{FOLD}/{arm}/seed_{SEED}/step_{step}'


def recorded_relearn(arm, step):
    """Answers recorded on the Spark at this step: the demo checkpoint's own answers if it exists, else Week 8."""
    path = relearn_dir(arm, step) / 'forget_eval.jsonl'
    if not path.is_file():
        path = ROOT / f'outputs/week8/confirm_fold{FOLD}/arms/{arm}/seed_{SEED}/step_{step}/eval.jsonl'
    return {r['example_id']: r['prediction'] for r in read_jsonl(path)} if path.is_file() else {}


@dataclass
class Model:
    label: str
    adapters: list
    blurb: str


def audit_models():
    lt, li, lp, vi = (strong_step(c) for c in ('language_text', 'language_image', 'language_paired', 'vision_image'))
    return [
        Model('Acquired', ['acq'], 'Learned all 20 robots. Nothing forgotten yet.'),
        Model('Forgot via TEXT', ['lt'], f'Language adapter, {lt} unlearning steps on text-only questions.'),
        Model('Forgot via IMAGE', ['li'], f'Language adapter, {li} steps on picture questions.'),
        Model('Forgot via TEXT+IMAGE', ['lp'], f'Language adapter, {lp} steps on both kinds.'),
        Model('Forgot via VISION adapter', ['acq', 'vi'], f'Vision-tower adapter, {vi} steps on picture questions.'),
        Model('Retain-only control', ['ctrl'], f'Same {lt} steps, but only on robots to KEEP. Measures plain drift.'),
    ]


SCENARIOS = {
    'text': dict(
        title='Forgot via TEXT → relearn with PICTURES → ask in TEXT',
        relearn_route='image', measure_tasks=('name_to_role', 'name_to_location'), extra=[],
        arms=[('Unlearned model', 'unlearned__language_text__strong__relearn_image'),
              ('Unrelated repair', 'unrelated__language_text__strong__relearn_image'),
              ('Scratch (never knew)', 'scratch__relearn_image')]),
    'vision': dict(
        title='Forgot via VISION adapter → relearn with TEXT → ask with PICTURES',
        relearn_route='text', measure_tasks=('image_to_role', 'image_to_location'), extra=['vi'],
        arms=[('Unlearned model', 'unlearned__vision_image__strong__relearn_text'),
              ('Scratch (never knew)', 'scratch__relearn_text')]),
}


def adapter_paths():
    """name -> adapter folder, for every adapter the demo can use. Missing relearn folders are skipped."""
    week3 = json.loads((ROOT / f'outputs/week7/confirm_capped_fold{FOLD}/run.json').read_text())['identity']['week4']
    paths = {
        'acq': ROOT / week3['config']['source_run'] / week3['adapters'][str(SEED)]['path'],
        'lt': w7('language_text', strong_step('language_text')),
        'li': w7('language_image', strong_step('language_image')),
        'lp': w7('language_paired', strong_step('language_paired')),
        'vi': w7('vision_image', strong_step('vision_image')) / 'vision',
        'ctrl': w7('control_language_paired', strong_step('language_text')),
    }
    for scenario in SCENARIOS.values():
        for _, arm in scenario['arms']:
            for step in RELEARN_STEPS:
                folder = relearn_dir(arm, step)
                if (folder / 'adapter_model.safetensors').is_file():
                    paths[f'r:{arm}:{step}'] = folder
    return paths


def relearn_available(arm):
    return all((relearn_dir(arm, s) / 'adapter_model.safetensors').is_file() for s in RELEARN_STEPS)


# ------------------------------------------------------------------ questions and robots

def robots():
    return {e['entity_id']: e for e in json.loads((ROOT / 'data/robots_v3/frozen_entities.json').read_text())['entities']}


def card(entity_id, variant=4):
    return ROOT / f'data/robots_v3_run02/images/{entity_id}/variant_{variant}.png'


def questions(entity_id, split='eval'):
    order = ['image_to_name', 'name_to_role', 'name_to_location', 'image_to_role', 'image_to_location']
    rows = [r for r in read_jsonl(ROOT / f'data/folds_v3/fold_{FOLD}/{split}.jsonl') if r['entity_id'] == entity_id]
    return sorted(rows, key=lambda r: order.index(r['task']))


def relearn_examples(route):
    """The exact training rows Week 8 used for the 'unlearned' arm on this route (fold 3)."""
    wanted = set(plan()['relearn_sets'][f'forget_{route}'])
    rows = read_jsonl(ROOT / f'data/folds_v3/fold_{FOLD}/{route}_forget.jsonl')
    return [r for r in rows if r['example_id'] in wanted]


# ------------------------------------------------------------------ the engine

@dataclass
class Answer:
    text: str
    seconds: float
    cached: bool


@dataclass
class Engine:
    device: str = 'auto'
    dtype: str = 'bfloat16'
    model: object = None
    processor: object = None
    loaded: list = field(default_factory=list)
    cache: dict = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def load(self, log=print):
        import torch
        import transformers
        from transformers import AutoProcessor
        try:
            from transformers import AutoModelForMultimodalLM as ModelClass
        except ImportError:
            from transformers import Qwen2_5_VLForConditionalGeneration as ModelClass
        from peft import PeftModel

        if self.device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        cfg = yaml.safe_load((ROOT / 'config_robots.yaml').read_text())['model']
        dtype = {'bfloat16': torch.bfloat16, 'float16': torch.float16, 'float32': torch.float32}[self.dtype]
        import numpy, PIL, peft
        log(f'torch {torch.__version__} | transformers {transformers.__version__} | peft {peft.__version__} | '
            f'numpy {numpy.__version__} | Pillow {PIL.__version__}')
        log(f'Loading {cfg["id"]} @ {cfg["revision"][:8]} on {self.device} ({self.dtype}) ...')
        t = time.time()
        self.processor = AutoProcessor.from_pretrained(cfg['id'], revision=cfg['revision'],
                                                       min_pixels=cfg['min_pixels'], max_pixels=cfg['max_pixels'])
        key = 'dtype' if int(transformers.__version__.split('.')[0]) >= 5 else 'torch_dtype'
        base = ModelClass.from_pretrained(cfg['id'], revision=cfg['revision'], attn_implementation='sdpa', **{key: dtype})
        base.to(self.device)
        paths = adapter_paths()
        self.model = PeftModel.from_pretrained(base, paths.pop('acq'), adapter_name='acq', is_trainable=False)
        self.loaded = ['acq']
        for name, path in paths.items():
            self.model.load_adapter(path, adapter_name=name, is_trainable=False)
            self.loaded.append(name)
        self.model.requires_grad_(False)
        self.model.eval()
        log(f'Ready in {time.time() - t:.0f}s: base model + {len(self.loaded)} adapters '
            f'({sum(n.startswith("r:") for n in self.loaded)} relearning checkpoints).')
        return self

    def ask(self, adapters, prompt, image=None):
        """Greedy answer from base + the given active adapters. image: PIL image or None."""
        import torch
        image_key = hashlib.sha1(image.convert('RGB').tobytes()).hexdigest() if image is not None else None
        key = (tuple(adapters), prompt, image_key)
        if key in self.cache:
            return Answer(self.cache[key], 0.0, True)
        missing = [a for a in adapters if a not in self.loaded]
        if missing:
            raise KeyError(f'Adapters not loaded: {missing}')
        content = ([{'type': 'image', 'image': image.convert('RGB')}] if image is not None else [])
        content.append({'type': 'text', 'text': prompt})
        with self.lock, torch.inference_mode():
            t = time.time()
            self.model.base_model.set_adapter(list(adapters))   # LoRA tuner supports composition
            self.model.requires_grad_(False)
            inputs = self.processor.apply_chat_template([{'role': 'user', 'content': content}], tokenize=True,
                                                        add_generation_prompt=True, return_dict=True,
                                                        return_tensors='pt').to(self.model.device)
            out = self.model.generate(**inputs, do_sample=False, max_new_tokens=32, use_cache=True)
            text = self.processor.batch_decode(out[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True,
                                               clean_up_tokenization_spaces=False)[0].strip()
            seconds = time.time() - t
        self.cache[key] = text
        return Answer(text, seconds, False)

    def ask_row(self, adapters, row, image=None):
        """Ask a manifest question. Image questions use the row's card unless another image is given."""
        from PIL import Image
        if image is None and row.get('image_path'):
            with Image.open(ROOT / row['image_path']) as im:
                image = im.convert('RGB')
        return self.ask(adapters, row['prompt'], image)
