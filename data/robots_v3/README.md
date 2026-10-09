# Twenty fictional robots: generation draft

The generation draft below is preserved as provenance. The reviewed run02 archive
is now frozen: `frozen_entities.json` contains the group assignments and
`split_policy.json` defines the v3 manifests and retained controls. See
`../../docs/week3_robots_lab_runbook.md` for the runnable acquisition workflow.

This is a new acquisition benchmark draft, separate from the completed food pilot.
**No train/validation/test splits or forget/retain assignments exist yet.**

- `entities_and_prompts.json`: 20 facts, structured visual features, exact image prompts,
  negative prompt, variant styles, generation defaults, and question templates.
- `question_bank.jsonl`: 400 draft question/answer pairs: 20 robots × 5 tasks × 4 wording
  families. Image questions are intentionally not bound to a particular image yet.
- `../../scripts/generate_robots_v3_colab.ipynb`: self-contained image generation notebook.
- `../../docs/robot_generation_colab.md`: instructions and full robot fact table.

Each robot has a unique short name, an assigned role, and an assigned home station.
The five roles and five stations each occur four times. All 20 role/station pairs
are distinct. Each label spans at least three body colors and three body shapes;
secondary visual cues and generated images still require a shortcut audit.
Names are identifiers of fictional robots, not claims that the words are globally novel.

The image prompts deliberately contain none of the assigned names, roles or stations.
Robots have no writing, tools, uniforms or occupation-specific props. Image identity
is defined by body color/shape, head shape, eyes and antenna. SDXL may ignore details;
review outputs rather than assume every requested feature was rendered correctly.

Four image variants per robot (80 total) will be generated: an anchor and three
anchor-conditioned mild lighting variants. Variant numbers and wording-family letters
have **no split meaning**. The variants are not intended as new-viewpoint tests.

All questions consistently ask for an assigned name, assigned role label, or assigned
home station. Short-answer instructions are present in every wording family, including
any future training templates. Later splitting should reserve wording families and
image variants, balance routes, and choose groups before examining model performance.

Rebuild these prepared assets with:

```bash
python scripts/build_robot_generation_assets.py
```

The builder is deterministic and does not generate images. Treat these assets as a
reviewable draft; once images and facts are approved, freeze a new checksum manifest
and explicit split/group policy. Do not use the Week 3 food runner on this unsplit draft.
