# Demo script: Forgetting Audit (target 4:00, hard cap 5:00)

App: `python demo/app.py --share --warm` on the Spark, opened in the Mac browser at 125% zoom.
Star robot: **Luma** (robot_04, fold 3, seed 423). Archivist, stationed at **Veyra**.
The answers quoted below are the ones the study recorded for these exact adapters. Rehearse once and confirm.

---

## 0:00–0:20 · Set up (Tab 1, Acquired selected)

**Show:** Luma's card and the fact line under it.

**Say:** "We invented 20 robots so we know the ground truth exactly. Each has a picture, a name, a job and a
home station. We taught them to Qwen2.5-VL-3B with a LoRA adapter. This is Luma: an archivist stationed at Veyra."

**Click:** *Ask this model* → all five rows green.

## 0:20–1:20 · The leak (Tab 1)

**Click:** model → **Forgot via TEXT**.

**Point at:**
- 🔤 name → station: **✗ Vanea**. "Ask by name and the model has forgotten where Luma lives."
- 🖼️ picture → station: **✓ Veyra**. "Show it her picture and it still knows. Same fact, different route."

**Say:** "This model was only made to forget with text questions. The answer is hidden on the text route,
not removed."

**Click:** *Compare all models*.

**Point at:**
- TEXT+IMAGE column → red on both routes. "Forgetting with both kinds of evidence closes the leak."
- Retain-only control → green. "Training with no forget set doesn't cause this. The forgetting does."
- VISION adapter column → mostly green for Luma on this wording. "Vision-side forgetting barely moved
  Luma here." (Honest: across all robots it removes picture answers. Luma is a weak case for it.)

**Live input (optional, 15 s):** open *Ask your own question*, type a made-up wording such as
`Which town does Luma live in? One word.` → *Ask all models*. Unrehearsed wording shows you didn't
cherry-pick the prompts. Read out whatever it says.

## 1:20–2:40 · Is it really gone? (Tab 2, scenario = TEXT, robot = Luma)

**Say:** "If it's only hidden, it should come back quickly. We fine-tune on 16 *picture* questions
about the forgotten robots, and we only ever ask the *text* question, which is never trained."

**Click:** open the accordion for a second to show the 16 training pictures, then close it.

**Click:** **▶ Play relearning**, and narrate while it steps:
- Step 0: unlearned ✗ Vanea · unrelated ✗ · scratch nonsense ("Luma is assigned the role of CEO").
- **Step 4 (16 pictures):** unlearned → **✓ Veyra**. Unrelated is still ✗, scratch is still ✗.
  "Sixteen picture examples, and the text answer it had 'forgotten' is back. The model that never knew
  Luma can't do that."
- Step 8: unrelated also gets Veyra back. **Say it out loud:** "Training on *other* robots repairs some of it
  too, so part of what looked like forgetting was general damage. That's why we have this control."
- Step 32: Luma's role may flip to ✗ "pioneer". Single answers are noisy late in training.

**Point at the right-hand plot:** "Over all 16 robots and both seeds, the unlearned model recovers
faster than scratch, +12 points of area under the curve, CI [+3.9, +20.8]. Luma is the clearest case,
not the typical one."

## 2:40–3:40 · Try to break it (Tab 3, robot = Luma)

Each ask takes about 3–5 s live. Do two or three edits:

1. **Recolor** (hue slider, roughly 120–180°) → *Ask the models*. Coral is one of Luma's defining features.
   Does the Acquired model still name her? Does the leak in "Forgot via TEXT" survive?
2. **Mirror + rotate 30°** → ask. Mild changes the model should survive.
3. **Hand sketch:** drop in a phone photo of a stick drawing (oval head, two eyes, top fin, cylinder body).
   "This is where it breaks." Read out what it says.

**Say:** "The leak isn't tied to one exact image. Where it survives an edit, the knowledge lives
in what the model sees, not in the text-answer pathway we suppressed."

## 3:40–4:00 · Takeaway

**Say:** "Forgetting through one modality hides the answer on that route. The knowledge is still
reachable through the other modality, and a few examples bring it back. If you audit unlearning, test
every route, and test relearning."

---

## Rehearsal checklist (do it once before recording)

- [ ] `verify.py` reported all answers identical (or the differences are not on this path).
- [ ] Run the script end to end once. Note what the break-it edits actually return and keep the two
      most telling ones (one that survives, one that breaks).
- [ ] Prepare the hand-sketch photo on the Mac desktop.
- [ ] Start the app with `--warm` within ~1 hour of recording. The share link dies when the process stops.
- [ ] Record with QuickTime (File → New Screen Recording), browser only, 125% zoom.
- [ ] Backup: if the app fails mid-recording, restart it. Warm-up takes about 2.5 min.
