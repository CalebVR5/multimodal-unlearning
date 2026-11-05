# Week 8 pilot review (fold 0, validation, development only)

Source: `outputs/week8/analysis/pilot_summary.md` (run `outputs/week8/pilot_fold0`, 36/36 runs complete,
none missing, every step-0 reproduction check passed). Fold 0 is development; nothing here is a
confirmatory claim, and no fold 1 to 4 reactivation run had started when this was written.

## Decision: rerun the pilot with a longer step grid (pilot B)

Rules from `docs/week8_plan.md`, "What the pilot may change":

| rule | result | triggered? |
|---|---|---|
| Broken: a run fails or step 0 does not reproduce | 36/36 complete, all reproduction checks passed | no |
| Too fast: unlearned and scratch at >= 90% by k = 1 everywhere | unlearned 0 to 12.5% at k = 1; scratch 0% | no |
| Too slow: scratch trained route < 50% at k = 16 | scratch 0/13 (image), 4/16 (text) | **yes** |

The scratch arm had not learned even the route it was trained on. Its training loss fell from about 4 to
about 2 nats over 16 steps and was still falling, and its answers were not yet in label format (it answers
role questions with invented names such as "Talos" or "Kael"). A scratch control that has not learned the
trained route cannot say how fast facts are learned from nothing, so the H4 comparison would be against a
floor rather than a control.

**Change (pilot B, `configs/week8/pilot_fold0_b.yaml`):** `relearn.steps` from `[0, 1, 2, 4, 8, 16]` to
`[0, 1, 2, 4, 8, 16, 32, 64]`. Nothing else changes. The plan named 32 as the extension, but at the
observed rate 32 steps is unlikely to bring scratch past 50%. 64 steps is 16 passes over the 16 relearning
examples, comparable to the ~17 epochs acquisition needed to learn the full benchmark. This stays within
the permitted change (the step grid) and is decided on fold 0 validation only. The first 16 batches of
each schedule are identical to pilot A (same seeded shuffles), so pilot B should reproduce pilot A's curves
up to k = 16 and adds k = 32 and 64.

**Freeze rule for pilot B:** freeze from pilot B if its scratch trained route reaches >= 50% at k = 64 in
both directions. If it still does not, freeze from pilot B anyway and report scratch as a lower bound
("not learned within 64 steps"), because further extension would be chasing the control rather than
testing the hypothesis. The learning rate is not raised: no rule allows it.

## What pilot A shows (development, for orientation only)

- **The relearning route is already intact in the unlearned models.** Their training loss is about 0.00
  from step 1 on, because unlearning removed the evidence route and left the opposite route answering
  correctly before any relearning (for example 11/16 image-route answers for language_text and 16/16
  text-route answers for language_image at step 0, both seeds). Opposite-route relearning
  therefore applies very little gradient. H4 here asks whether reinforcing the surviving route pulls the
  lost route back, and longer grids will not change that gradient size.
- **language_text (forgot text, relearn image):** almost no text-route recovery (unlearned 6.2% at k = 16,
  unrelated 6.2%). The text-route forgetting stays put under image-route relearning.
- **language_image and language_paired (relearn text, measure image):** partial image-route recovery,
  above the unrelated-relearning control: unlearned minus unrelated AUC +17.5 pts (language_image, 4
  robots) and +14.4 pts (language_paired, 3 robots).
- **vision_image:** few forgotten facts (4 fact-seed pairs) and a non-monotone curve. The untargeted
  robots' image route dropped from 26 to 19 of 31 for seed 423, so text relearning may disturb image answers
  in the composed vision model. Watch this on folds 1 to 4.
- **Acquired control:** stays at 90 to 100% except one language_paired dip to 75% at k = 16, so relearning
  four robots perturbs the other route slightly.
- **Selected-point arms:** 1 to 2 robots each, too few to read.

## Pilot B result

Source: `outputs/week8/analysis/pilot_b_summary.md` (fold 0, validation, development only).

- **Freeze rule met.** At k = 64 the scratch arm's trained route reached 10/13 (77%) on image and 16/16 on
  text, so the "learned within 64 steps" condition holds in both directions. Pilot B was frozen as the
  confirmatory config (`week 8 freeze pilot b`, Oct 29), with no other change.
- **Reproduction.** Steps 0 to 16 follow the same seeded schedules as pilot A. Every step-0 reproduction
  check passed.
- **Fold 0 picture (orientation only).** language_text unlearned - scratch AUC -0.3 [-4.2, +4.5];
  language_image +23.8 [+1.8, +48.2]; language_paired +6.5 (relearn image) and +30.2 (relearn text);
  vision_image +2.4. All rest on 3 to 4 robots, so none is read as a result.
- Scratch still learns the trained route more slowly than the unlearned and acquired arms. The paper
  reports this beside H4: scratch is a valid control, but it is not at ceiling.
