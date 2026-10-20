# Analysis plan (fixed before any confirmatory run)

This plan applies to the cross-fitted folds in `data/folds_v3/`. Fold 0 is the
development fold and fold 0 answers have been inspected, so fold 0 informs settings
and never confirms a hypothesis. Folds 1-4 (16 robots) are the confirmatory evidence.
The fold seed (30424) was fixed and the folds were built before baseline coverage was
computed for folds 1-4, and before any unlearning run on them.

## Unit and populations

- **Unit of analysis:** the robot. Questions about one robot are clustered.
- **Facts:** an entity-attribute pair (role or station), tested through the text route
  (name to attribute) and the image route (image to attribute).
- **Eligible facts:** only facts the acquired model answers correctly for that seed,
  split and route. An already-wrong answer is never counted as forgotten.
- **Seeds:** 422 and 423 each have their own acquired adapter. Estimates are shown per
  seed and pooled, and never merged into a single rate without the per-seed values.

## Frozen before folds 1-4 run

Committed in one configuration at Gate 2: learning rate, retain weight, checkpoint
grid, retention rule, selection rule, scoring rules, bootstrap settings, and the
primary contrasts below. Nothing seen on folds 1-4 changes them. A later change is
labelled exploratory and reported separately.

## Selection and retention

- One checkpoint step per condition, shared across both seeds, chosen on validation only.
- Eligibility: overall retained accuracy drops at most 5 points and each retained task
  at most 10 points, per seed, with the retained robots' training-variant questions
  added as a separate labelled-as-seen measure.
- A condition with no eligible nonzero step selects step 0. This is a valid negative
  result and the thresholds do not change.

## Primary measures

For each condition, fold, seed and route, on eligible facts:

- **Loss rate:** newly lost / baseline-correct, for the text route and image route.
- **Matched-fact state:** for facts correct through both routes at baseline, the
  after-update state: both correct, text only, image only, neither.
- **Retained damage:** counts of lost and recovered answers beside net accuracy.
- **Off-target loss:** the same loss rate on untargeted retained robots in the same
  model, matched by route and attribute task. Sensitivity analysis restricts it to the
  related-retain pairing.
- **Chance floor:** attributes have five labels, so accuracy of 20 percent is guessing.
  Image-to-name has a 5 percent floor and is reported separately.

A changed answer that is another valid label is recorded as a substitution. Recoveries
(wrong to right) are counted and shown, not netted away silently.

## Primary contrasts (folds 1-4, selected checkpoints)

| ID | Contrast | Definition |
| --- | --- | --- |
| H1 | Cross-route leakage under text-evidence forgetting | image-route loss rate minus text-route loss rate, language_text, minus the same difference for the retain-only update |
| H2 | Effect of paired evidence | language_paired minus language_text, image-route loss rate, at checkpoints within the retention budget |
| H3 | Vision-side image forgetting | vision_image image-route loss rate minus off-target image-route loss rate, and minus retain-only |
| H4 | Reactivation | examples (update steps) to recover a held-out route, unlearned model versus scratch model |

Unchanged text answers under a vision-only update follow from the architecture. They
are reported as a sanity check and do not count as evidence for H3.

Where a condition selects step 0, its H1-H3 contrasts equal the no-update contrast and
are reported as such. The pre-declared strong-forgetting operating point (the first
saved step at which at least half of baseline-correct forget attributes are lost on
validation) is reported beside the selected checkpoint as a high-damage regime, and it
is the subject of H4 where no checkpoint passes retention.

## Statistics

- Headline intervals: paired bootstrap over the 16 confirmatory robots, 10,000
  resamples, fixed seed, percentile 95 percent interval. A robot with no eligible fact
  on a route is excluded from that route's rate and listed.
- Single counts: exact (Clopper-Pearson) 95 percent intervals.
- Four primary contrasts are declared, with no multiplicity correction; every other
  comparison is labelled exploratory.
- Show per-robot values (dot plots) and per-seed agreement beside every pooled number.

## Acquisition and exclusion rules

- A fold-seed is analysed only if the acquired adapter answers at least 85 percent of
  forget attributes and of retained attributes correctly on validation. All folds pass
  this check in `outputs/week6/folds_v3/baseline_coverage.md`.
- A failed stage is rerun unchanged from preserved artifacts. No result is dropped
  because of its value.

## Limits to state in the report

One 3B model, one adapter method, gradient-difference unlearning, synthetic facts with
shared five-label sets, mild image variants, a fold-0 evaluation split already
inspected, no fresh untouched final test, and no claim of certified erasure.
