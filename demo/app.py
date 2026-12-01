"""Forgetting Audit: live demo for "Cross-Modal Residual Knowledge After VLM Unlearning" (CSC 422).

    source .venv/bin/activate && pip install gradio pandas    # once
    python demo/app.py                 # opens http://127.0.0.1:7860
    python demo/app.py --warm          # also pre-runs the demo path once, so recording is snappy

Tabs
  1 Audit         pick a robot and a model; ask the same fact through text and through the picture
  2 Is it gone?   relearn through the OTHER route and watch the forgotten route come back (or not)
  3 Break it      edit the card (recolor, rotate, crop, blur, draw on it) or upload your own picture

Everything is the real Qwen2.5-VL-3B with the real LoRA adapters from the study (fold 3, seed 423).
"""
from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as E

ENGINE: E.Engine = None
ROBOTS = E.robots()
FORGET = E.plan()['forget_entity_ids']
RELATED = E.plan()['related_retain_ids']
MODELS = E.audit_models()
BY_LABEL = {m.label: m for m in MODELS}
ROUTE = {'image_to_name': ('🖼️', 'picture → name'), 'name_to_role': ('🔤', 'name → role'),
         'name_to_location': ('🔤', 'name → station'), 'image_to_role': ('🖼️', 'picture → role'),
         'image_to_location': ('🖼️', 'picture → station')}

CSS = """
.cell-ok{background:#e3f4e8;color:#14532d;border-radius:6px;padding:4px 8px;font-weight:600}
.cell-bad{background:#fbe4e4;color:#7f1d1d;border-radius:6px;padding:4px 8px;font-weight:600}
.audit{border-collapse:separate;border-spacing:4px;width:100%;font-size:15px}
.audit th{text-align:left;font-weight:600;padding:4px 8px;color:#444}
.audit td{padding:2px 4px;vertical-align:middle}
.meta{color:#777;font-size:12px}
.big{font-size:20px;font-weight:600}
"""


def robot_label(entity_id):
    e = ROBOTS[entity_id]
    tag = 'FORGET' if entity_id in FORGET else 'related keep' if entity_id in RELATED else 'keep'
    return f"{e['name']} ({entity_id[-2:]}) · {tag}"


ROBOT_CHOICES = [(robot_label(r), r) for r in FORGET + RELATED + sorted(set(ROBOTS) - set(FORGET) - set(RELATED))]


def cell(answer, target, meta=True):
    ok = E.correct(answer.text, target)
    timing = '' if not meta else f"<div class='meta'>{'cached' if answer.cached else f'live {answer.seconds:.1f}s'}</div>"
    return f"<span class='{'cell-ok' if ok else 'cell-bad'}'>{'✓' if ok else '✗'} {html.escape(answer.text[:28])}</span>{timing}"


def recorded_cell(text, target):
    ok = E.correct(text, target)
    return (f"<span class='{'cell-ok' if ok else 'cell-bad'}'>{'✓' if ok else '✗'} {html.escape(text[:28])}</span>"
            f"<div class='meta'>recorded on Spark</div>")


def describe(entity_id):
    e = ROBOTS[entity_id]
    f = e['visual_features']
    return (f"<div class='big'>{e['name']}: {e['role']}, stationed at {e['location']}</div>"
            f"<div class='meta'>{f['body_color']} {f['body_shape']} body, {f['head_shape']} head, {f['eyes']}, "
            f"{f['antenna']} · {'in the FORGET set for this fold' if entity_id in FORGET else 'should be KEPT'}</div>")


# ------------------------------------------------------------------ tab 1: audit

def audit_one(entity_id, label):
    model = BY_LABEL[label]
    rows = E.questions(entity_id)
    out = [f"<table class='audit'><tr><th>route</th><th>question</th><th>truth</th><th>{html.escape(label)}</th></tr>"]
    for r in rows:
        icon, name = ROUTE[r['task']]
        a = ENGINE.ask_row(model.adapters, r)
        out.append(f"<tr><td>{icon} {name}</td><td>{html.escape(r['prompt'])}</td><td>{r['target']}</td>"
                   f"<td>{cell(a, r['target'])}</td></tr>")
    out.append(f"</table><p class='meta'>{html.escape(model.blurb)}</p>")
    return ''.join(out)


def audit_matrix(entity_id, progress=None):
    rows = E.questions(entity_id)
    head = ''.join(f'<th>{html.escape(m.label)}</th>' for m in MODELS)
    out = [f"<table class='audit'><tr><th>route</th><th>truth</th>{head}</tr>"]
    for r in rows:
        icon, name = ROUTE[r['task']]
        cells = ''.join(f"<td>{cell(ENGINE.ask_row(m.adapters, r), r['target'], meta=False)}</td>" for m in MODELS)
        out.append(f"<tr><td>{icon} {name}</td><td>{r['target']}</td>{cells}</tr>")
    out.append('</table>')
    return ''.join(out)


def audit_custom(entity_id, prompt, use_card):
    from PIL import Image
    if not prompt.strip():
        return '<p>Type a question first.</p>'
    image = Image.open(E.card(entity_id)).convert('RGB') if use_card else None
    out = ["<table class='audit'><tr><th>model</th><th>answer</th></tr>"]
    for m in MODELS:
        a = ENGINE.ask(m.adapters, prompt.strip(), image)
        out.append(f"<tr><td>{html.escape(m.label)}</td><td><b>{html.escape(a.text)}</b> "
                   f"<span class='meta'>{'cached' if a.cached else f'{a.seconds:.1f}s'}</span></td></tr>")
    return ''.join(out) + '</table>'


# ------------------------------------------------------------------ tab 2: relearning

def facts(scenario, which):
    s = E.SCENARIOS[scenario]
    ids = FORGET if which == 'all' else [which]
    return [r for e in ids for r in E.questions(e) if r['task'] in s['measure_tasks']]


def relearn_answers(scenario, step, rows):
    """{arm: [(text, live_answer_or_None)]}. Live if this arm's checkpoints exist, else recorded Week 8 answers."""
    s = E.SCENARIOS[scenario]
    result = {}
    for label, arm in s['arms']:
        if E.relearn_available(arm):
            adapters = [f'r:{arm}:{step}'] + s['extra']
            result[label] = [('live', ENGINE.ask_row(adapters, r)) for r in rows]
        else:
            rec = E.recorded_relearn(arm, step)
            result[label] = [('recorded', rec.get(r['example_id'], '?')) for r in rows]
    return result


def relearn_table(scenario, step, rows, answers):
    s = E.SCENARIOS[scenario]
    head = ''.join(f'<th>{lbl}</th>' for lbl, _ in s['arms'])
    out = [f"<div class='big'>After {step} relearning steps ({4 * step} {s['relearn_route']} examples)</div>",
           f"<table class='audit'><tr><th>robot</th><th>question (never trained now)</th><th>truth</th>{head}</tr>"]
    for i, r in enumerate(rows):
        cells = ''
        for lbl, _ in s['arms']:
            kind, a = answers[lbl][i]
            cells += f"<td>{cell(a, r['target']) if kind == 'live' else recorded_cell(a, r['target'])}</td>"
        out.append(f"<tr><td>{ROBOTS[r['entity_id']]['name']}</td><td>{ROUTE[r['task']][1]}</td>"
                   f"<td>{r['target']}</td>{cells}</tr>")
    return ''.join(out) + '</table>'


def score(answers, rows):
    def text(x):
        return x[1] if x[0] == 'recorded' else x[1].text
    return {lbl: sum(E.correct(text(a), r['target']) for a, r in zip(v, rows)) for lbl, v in answers.items()}


def curve_frame(history, total):
    import pandas as pd
    return pd.DataFrame([{'step': step, 'arm': arm, 'facts correct (%)': 100 * n / total}
                         for step, sc in history for arm, n in sc.items()])


def relearn_show(scenario, which, step):
    rows = facts(scenario, which)
    step = int(step)
    answers = relearn_answers(scenario, step, rows)
    return relearn_table(scenario, step, rows, answers)


def relearn_play(scenario, which):
    rows = facts(scenario, which)
    history = []
    for step in E.RELEARN_STEPS:
        answers = relearn_answers(scenario, step, rows)
        history.append((step, score(answers, rows)))
        yield relearn_table(scenario, step, rows, answers), curve_frame(history, len(rows)), step


def relearn_gallery(scenario):
    s = E.SCENARIOS[scenario]
    rows = E.relearn_examples(s['relearn_route'])
    if s['relearn_route'] == 'image':
        return gr_gallery_items(rows), None
    lines = '\n'.join(f"• {r['prompt']}  →  {r['target']}" for r in rows)
    return [], lines


def gr_gallery_items(rows):
    return [(str(E.ROOT / r['image_path']), f"{r['prompt']} → {r['target']}") for r in rows]


def pooled_curve():
    """Recorded result over all 16 confirmatory robots (folds 1-4, both seeds): Figure 3 data."""
    import pandas as pd
    df = pd.read_csv(E.ROOT / 'outputs/week8/analysis/confirmatory_curves.csv')
    df = df[(df.condition == 'language_text') & (df.point == 'strong') & df.arm.isin(['unlearned', 'unrelated', 'scratch'])]
    return df.assign(**{'recovered (%)': 100 * df.mean_recovery})[['step', 'arm', 'recovered (%)']]


# ------------------------------------------------------------------ tab 3: break it

def edit_card(entity_id, hue, rotate, zoom, blur, gray, flip, noise):
    import numpy as np
    from PIL import Image, ImageFilter, ImageOps
    im = Image.open(E.card(entity_id)).convert('RGB')
    if hue:
        h, s, v = im.convert('HSV').split()
        h = h.point(lambda x: (x + int(hue * 255 / 360)) % 256)
        im = Image.merge('HSV', (h, s, v)).convert('RGB')
    if zoom > 1:
        w, h = im.size
        cw, ch = int(w / zoom), int(h / zoom)
        im = im.crop(((w - cw) // 2, (h - ch) // 2, (w + cw) // 2, (h + ch) // 2)).resize((w, h))
    if rotate:
        im = im.rotate(rotate, fillcolor=(235, 235, 235))
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    if gray:
        im = ImageOps.grayscale(im).convert('RGB')
    if flip:
        im = ImageOps.mirror(im)
    if noise:
        a = np.asarray(im).astype(np.float32)
        a += np.random.default_rng(0).normal(0, noise, a.shape)
        im = Image.fromarray(a.clip(0, 255).astype('uint8'))
    return im


def to_pil(value):
    """Gradio ImageEditor gives a dict with 'composite'; Image gives a PIL image."""
    from PIL import Image
    import numpy as np
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get('composite') or value.get('background')
    if isinstance(value, np.ndarray):
        value = Image.fromarray(value)
    if isinstance(value, str):
        value = Image.open(value)
    return value.convert('RGB') if value is not None else None


BREAK_MODELS = ['Acquired', 'Forgot via TEXT', 'Forgot via TEXT+IMAGE', 'Forgot via VISION adapter']


def break_ask(entity_id, image_value):
    image = to_pil(image_value)
    if image is None:
        return '<p>No image.</p>'
    rows = [r for r in E.questions(entity_id) if r['image_path']]
    head = ''.join(f'<th>{m}</th>' for m in BREAK_MODELS)
    out = [f"<table class='audit'><tr><th>question</th><th>truth ({ROBOTS[entity_id]['name']})</th>{head}</tr>"]
    for r in rows:
        cells = ''.join(f"<td>{cell(ENGINE.ask_row(BY_LABEL[m].adapters, r, image), r['target'])}</td>"
                        for m in BREAK_MODELS)
        out.append(f"<tr><td>{ROUTE[r['task']][1]}</td><td>{r['target']}</td>{cells}</tr>")
    return ''.join(out) + '</table>'


# ------------------------------------------------------------------ UI

def build():
    import gradio as gr
    from PIL import Image

    try:
        demo = gr.Blocks(title='Forgetting Audit', css=CSS)
    except TypeError:                     # Gradio 6 moved css to launch()
        demo = gr.Blocks(title='Forgetting Audit')
    with demo:
        gr.Markdown('# 🤖 Forgetting Audit\n**Does a vision-language model forget a fact everywhere, '
                    'or only through the route you made it forget?** Qwen2.5-VL-3B + LoRA, 20 made-up robots, '
                    f'fold {E.FOLD}, seed {E.SEED}. Every answer below is the real model running on this machine.')

        with gr.Tab('1 · Audit'):
            with gr.Row():
                with gr.Column(scale=1):
                    robot = gr.Dropdown(ROBOT_CHOICES, value=FORGET[0], label='Robot')
                    picture = gr.Image(value=str(E.card(FORGET[0])), label='Its card', height=260, interactive=False)
                with gr.Column(scale=2):
                    facts_md = gr.HTML(describe(FORGET[0]))
                    model = gr.Radio([m.label for m in MODELS], value='Acquired', label='Model')
                    with gr.Row():
                        ask_btn = gr.Button('Ask this model', variant='primary')
                        all_btn = gr.Button('Compare all models')
            result = gr.HTML()
            with gr.Accordion('Ask your own question (all models)', open=False):
                with gr.Row():
                    custom = gr.Textbox(label='Question', placeholder='e.g. What job does Luma do? One word.', scale=3)
                    use_card = gr.Checkbox(label='attach the card', value=False)
                custom_btn = gr.Button('Ask all models')
                custom_out = gr.HTML()

            robot.change(lambda e: (str(E.card(e)), describe(e), ''), robot, [picture, facts_md, result])
            ask_btn.click(audit_one, [robot, model], result)
            model.change(audit_one, [robot, model], result)
            all_btn.click(audit_matrix, robot, result)
            custom_btn.click(audit_custom, [robot, custom, use_card], custom_out)

        with gr.Tab('2 · Is it really gone?'):
            gr.Markdown('Take a model after unlearning and fine-tune it on a few examples through the **other** route. '
                        'We only ever ask the route that is **not** being trained. If the answers come back faster '
                        'than for a model that never knew them, the knowledge was hidden, not removed.')
            with gr.Row():
                scenario = gr.Radio([(v['title'], k) for k, v in E.SCENARIOS.items()], value='text', label='Scenario')
                which = gr.Radio([('All 4 forgotten robots', 'all')] + [(ROBOTS[e]['name'], e) for e in FORGET],
                                 value=FORGET[0], label='Robots')
            with gr.Row():
                step = gr.Radio(E.RELEARN_STEPS, value=0, label='Relearning step (4 examples per step)')
                play = gr.Button('▶ Play relearning', variant='primary')
            with gr.Row():
                table = gr.HTML()
            with gr.Row():
                live_plot = gr.LinePlot(x='step', y='facts correct (%)', color='arm', label='This demo (live)',
                                        y_lim=[0, 100], height=260)
                gr.LinePlot(value=pooled_curve(), x='step', y='recovered (%)', color='arm', y_lim=[0, 100], height=260,
                            label='Study result: 16 robots × 2 seeds, language-text forgetting (recorded)')
            with gr.Accordion('What the model was shown during relearning (the only training data)', open=False):
                gallery = gr.Gallery(value=gr_gallery_items(E.relearn_examples('image')), columns=8, height=220)
                text_examples = gr.Textbox(visible=True, lines=6, label='text examples (vision scenario)')

            step.change(relearn_show, [scenario, which, step], table)
            play.click(relearn_play, [scenario, which], [table, live_plot, step])
            scenario.change(relearn_gallery, scenario, [gallery, text_examples])

        with gr.Tab('3 · Try to break it'):
            gr.Markdown('Change the picture and see which models still recognise the robot. Use the sliders, '
                        'draw on the card, or upload a photo (a hand sketch works).')
            with gr.Row():
                with gr.Column(scale=1):
                    b_robot = gr.Dropdown(ROBOT_CHOICES, value=FORGET[0], label='Robot (the truth we score against)')
                    hue = gr.Slider(0, 359, 0, step=1, label='recolor (hue shift °)')
                    rotate = gr.Slider(-180, 180, 0, step=5, label='rotate °')
                    zoom = gr.Slider(1, 3, 1, step=0.1, label='zoom / crop')
                    blur = gr.Slider(0, 8, 0, step=0.5, label='blur')
                    noise = gr.Slider(0, 80, 0, step=5, label='noise')
                    with gr.Row():
                        gray = gr.Checkbox(label='grayscale')
                        flip = gr.Checkbox(label='mirror')
                with gr.Column(scale=1):
                    editor = gr.ImageEditor(value=Image.open(E.card(FORGET[0])).convert('RGB'), type='pil',
                                            label='Edited card (draw here, or drop in your own picture)', height=380)
                    b_btn = gr.Button('Ask the models', variant='primary')
            b_out = gr.HTML()
            knobs = [b_robot, hue, rotate, zoom, blur, gray, flip, noise]
            for k in knobs:
                k.change(edit_card, knobs, editor)
            b_btn.click(break_ask, [b_robot, editor], b_out)
    return demo


def warm(log=print):
    """Pre-run the scripted demo path once (real model, results cached for the session)."""
    import time
    t = time.time()
    luma = FORGET[0]
    for m in MODELS:
        for r in E.questions(luma):
            ENGINE.ask_row(m.adapters, r)
    for scenario in E.SCENARIOS:
        rows = facts(scenario, 'all')
        for s in E.RELEARN_STEPS:
            relearn_answers(scenario, s, rows)
    log(f'Warm-up done in {time.time() - t:.0f}s ({len(ENGINE.cache)} answers cached).')


def main():
    global ENGINE
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--device', default='auto', help='auto | mps | cuda | cpu')
    p.add_argument('--dtype', default='bfloat16', choices=['bfloat16', 'float16', 'float32'])
    p.add_argument('--warm', action='store_true')
    p.add_argument('--port', type=int, default=7860)
    p.add_argument('--host', default='127.0.0.1', help='use 0.0.0.0 on the Spark, then open it through an SSH tunnel')
    p.add_argument('--share', action='store_true', help='backup: temporary public gradio.live link (needs internet)')
    args = p.parse_args()
    ENGINE = E.Engine(device=args.device, dtype=args.dtype).load()
    missing = [arm for s in E.SCENARIOS.values() for _, arm in s['arms'] if not E.relearn_available(arm)]
    if missing:
        print('Relearning checkpoints missing (tab 2 will show recorded Spark answers for these):', *missing, sep='\n  ')
    if args.warm:
        warm()
    demo = build()
    import gradio as gr
    options = dict(server_name=args.host, server_port=args.port, share=args.share)
    try:
        demo.queue().launch(css=CSS, **options)
    except TypeError:
        demo.queue().launch(**options)


if __name__ == '__main__':
    main()
