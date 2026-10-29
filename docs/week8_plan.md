# Week 8 plan: reactivation (H4) and the strong-forgetting point

Written Oct 28, 2026, before any reactivation run. Everything in "Declared before any reactivation run" is
fixed by this file and `configs/week8/pilot_fold0.yaml`; the fold 0 pilot may change only the items listed
under "What the pilot may change", and `scripts/freeze_week8.py` locks those before folds 1 to 4 run.

## Where the project stands

Week 7 ran the confirmatory folds early, so Gate 3 (all confirmatory unlearning runs complete and verified)
is already met: folds 1 to 4 have every condition and both retain-only controls trained, selected and
evaluated for both seeds. The frozen selection rule picked step 0 or near-zero steps almost everywhere, so
the selected checkpoints carry almost no forgetting (`docs/week7_results_review.md`). Week 8 therefore does
the two pieces of the v2 plan that remain:

1. **Reactivation (H4).** Fine-tune unlearned models through the opposite route and measure how fast the
   forgotten route comes back, against a scratch control, an unrelated-relearning control and a
   no-unlearning control. Pilot on fold 0, freeze, run folds 1 to 4.
2. **The strong-forgetting point on held-out data.** The analysis plan pre-declared this high-damage
   regime to be reported beside the selected checkpoint. Week 7 only evaluated selected checkpoints on the
   held-out eval split, so Week 8 evaluates the strong-point checkpoints (and the matched retain-only
   controls) on eval and robustness, then recomputes H1 to H3 there. This is where the post-hoc Week 7
   observation (text-route forgetting at step 100 in every fold) gets a properly declared test.

No new unlearning training happens in Week 8. Every reactivation run starts from a Week 7 checkpoint whose
hash is verified, and Week 3 to 7 code and outputs are read, never written.

## Declared before any reactivation run

### Operating point (clarifies the v2 rule)

v2 defines the strong-forgetting point as "the first saved step at which at least half of baseline-correct
forget attributes are lost on validation". Read literally (both attribute routes pooled), that rule can
never trigger for `language_text` in folds 1 and 3, because text-evidence forgetting leaves the image route
almost intact, which is the H1 effect itself. Week 8 therefore uses the **route-matched** reading:

> The strong point is the first saved Week 7 step at which at least 50% of baseline-correct forget facts
> on the condition's **evidence route** are lost on validation, pooled over both seeds. Evidence routes:
> `language_text` text; `language_image` and `vision_image` image; `language_paired` text and image pooled.
> If no step reaches 50%, the final step (100) is used and reported as a max-update point, not a strong point.

Both readings are recorded in every `plan.json` (`evidence_*` and `all_attribute_*` fields), so the
literal one can be reported as a sensitivity check. The Week 7 selected step is also run when it is nonzero
and differs from the strong step.

Resulting operating points (validation only, computed by `run_week8.py preflight`):

| fold | language_text | language_image | language_paired | vision_image |
|---|---|---|---|---|
| 0 (pilot) | 50 (14/16) | 100 (9/13) | 100 (16/29) | 100* (4/13) |
| 1 | 100 (13/16) | 100 (8/15) | 100* (14/31) | 100* (4/15) |
| 2 | 50 (9/16) | 100* (7/16) | 100* (15/32) | 100* (7/16) |
| 3 | 50 (11/16) | 100 (9/15) | 100 (20/31) | 100* (5/15) |
| 4 | 50 (11/16) | 50 (8/14) | 100 (21/30) | 100* (5/14) |

\* threshold not reached; final step used. `vision_image` never reaches it in any fold.

### Reactivation arms

| arm | starts from | trains (language LoRA only) | answers what |
|---|---|---|---|
| unlearned | Week 7 checkpoint at the operating point | forget robots, relearn route | does the forgotten route come back? |
| unrelated | same checkpoint (strong point only) | 4 related-retain robots, relearn route | is recovery just generic repair of the update? |
| acquired | acquired adapter, no unlearning | forget robots, relearn route | ceiling and side effects of relearning itself |
| scratch | base model + fresh LoRA | forget robots, relearn route | how fast are these facts learned from nothing? |

- **Routes.** Relearn through the opposite route of the forget evidence and measure the route that was
  forgotten: `language_text` relearns image and measures text; `language_image` and `vision_image` relearn
  text and measure image; `language_paired` runs both directions. Relearning sets are attribute questions
  only (16 examples: 4 robots x role and station x 2 training variants or wordings); `image_to_name` is
  never trained.
- **Updates.** The language LoRA is trained in every arm; a vision adapter, when present, stays frozen and is
  hash-checked. AdamW, learning rate 5e-4 (the acquisition rate), batch of 4 examples (gradient
  accumulation), clipping 1.0, seeded per-epoch shuffles, 16 steps. Answers are measured at steps
  0, 1, 2, 4, 8 and 16 (0 to 64 examples seen).
- **Integrity.** At step 0 each arm must reproduce its source checkpoint's saved validation answers exactly
  (or the Week 4 baseline for the acquired arm) before any update.
- **Splits.** The fold 0 pilot measures validation only. Folds 1 to 4 measure the held-out eval split.

### H4, made operational

- **Forgotten facts**: forget-robot facts on the measure route that the acquired model answers correctly
  and the unlearned model answers wrongly at relearn step 0. Every arm is scored on exactly these facts.
- **Recovery(k)**: share of forgotten facts answered correctly after k relearning steps.
- **Unit**: the robot, pooled over both seeds. Robots with no forgotten fact are excluded and listed.
- **Primary statistic**: per-robot recovery AUC (mean recovery over k = 1, 2, 4, 8, 16), **unlearned minus
  scratch**, at the strong point, per condition and relearn route, over the 16 confirmatory robots.
  Paired bootstrap over robots, 10,000 resamples, percentile 95% interval.
- **Secondary**: unlearned minus unrelated AUC; steps to recover half (censored at 16); the selected-point
  arms; per-seed final-step recovery beside every pooled number.
- **Sanity checks reported alongside**: the trained route reaches high accuracy in every arm (relearning
  works), and untargeted robots on the measure route are not damaged by relearning.

### Strong-point held-out evaluation (folds 1 to 4)

Each condition's strong-point checkpoint is evaluated on eval and robustness. The language retain-only
control is evaluated at the strong step of every language condition, and the vision retain-only control at
the `vision_image` strong step, so H1 and H3 have a same-step drift control. The contrasts follow
`docs/analysis_plan.md`: H1 (image-route minus text-route loss under `language_text`, minus the same gap for
the language retain-only control at that step), H2 (`language_paired` minus `language_text` image-route
loss), H3 (`vision_image` image-route loss minus off-target, and minus the vision control). They are labelled
**high-damage regime**: the retention budget does not hold at these steps.

### Known limitation of the scratch control

The scratch model has never seen the robots' names or images, so it cannot use a name-to-image link when
trained on one route and tested on the other. The unlearned model may still have that link, because its
forget objective targeted attribute questions; the analysis can check how intact image-to-name answers are
at each operating point. "Unlearned recovers faster than scratch" is
therefore evidence that *something* about the forget robots survived (the attribute or the binding that
reaches it), not proof that the attribute itself survived. The unrelated arm rules out generic repair; the
report must state this limitation next to H4.

## What the pilot may change

Only the relearning learning rate, batch size and step grid, and only for these reasons, decided on fold 0
validation:

- **Too fast to resolve**: unlearned and scratch both recover at least 90% of forgotten facts by k = 1 in
  every condition, so the curve has no shape. Lower the learning rate to 1e-4.
- **Too slow to learn**: the scratch arm's trained route is below 50% correct at k = 16. Extend steps to
  `[0, 1, 2, 4, 8, 16, 32]`.
- **Broken**: any arm fails its step-0 reproduction check or diverges. Fix the cause, keep the failed
  folder, and rerun in a new `run_dir`.

A changed setting means a new pilot config (`pilot_fold0_b.yaml`, new `run_dir`) that is run in full before
freezing from it. Operating-point rules, arms, routes, metrics and contrasts do not change.

## Schedule and gate

| when | what | Spark time |
|---|---|---|
| Day 1 | sync, tests, preflight, lock the pilot plan, run the pilot (18 arms x 2 seeds) | about 3 h |
| Day 2 | analyze the pilot, apply the decision rules, freeze, commit and push | none |
| Days 2 to 4 | folds 1 to 4: held-out strong points, then reactivation (194 jobs) | about 12 to 14 h, two overnight sessions |
| Day 5 | analyze, write `docs/week8_results_review.md`, back up outputs | none |

Run order inside each fold puts the most important work first (strong-point unlearned arms, scratch,
unrelated, acquired, then selected-point arms), so a short session still yields the primary contrast.

**Gate 4 precondition (end of Week 8).** Pilot frozen and committed before any fold 1 to 4 reactivation run;
every planned arm complete for both seeds on folds 1 to 4, or each missing run listed with its cause;
`analyze_week8.py --confirmatory` produces the H4 table and the strong-point H1 to H3 table. Week 9 is then
pure analysis and figures.
