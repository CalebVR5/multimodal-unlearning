# Week 3 deliberation and proposed Week 4 plan

Reviewed 2026-10-08. This is a planning recommendation based on the saved Week 3
artifacts, not a new experiment or a modification to the frozen results.

**Decision: do not begin unlearning. Build a smaller, cleaner association pilot,
while first separating prompt interpretation from knowledge acquisition.** The
85% gate failed, but the evidence does not establish that the food images or the
model are intrinsically incapable of supporting the experiment.

## Evidence from the completed run

Sources: `outputs/week3/default/report.md`, `report.json`, `selection.json`, both
`seed_*/training.json`, all epoch summaries, final raw predictions and location
controls. The proposal and benchmark conventions were also reviewed.

| Measure | Seed 422 | Seed 423 |
| --- | --- | --- |
| Final validation association accuracy | 58.3% (70/120) | 69.2% (83/120) |
| Final test association accuracy | 28.3% (34/120) | 30.8% (37/120) |
| Validation image → role | 86.7% (26/30) | 90.0% (27/30) |
| Test image → role | 6.7% (2/30) | 10.0% (3/30) |
| Validation name → role | 46.7% (14/30) | 70.0% (21/30) |
| Test name → role | 6.7% (2/30) | 10.0% (3/30) |
| Test image → name | 53.3% (16/30) | 70.0% (21/30) |
| Test name → location | 26.7% (8/30) | 40.0% (12/30) |
| Test image → location | 73.3% (22/30) | 63.3% (19/30) |
| Image → location with no image | 0/30 | 0/30 |
| Swapped-image answers matching donor location | 22/30 | 19/30 |
| Mean training loss, first → final epoch | 2.514 → 0.185 | 2.519 → 0.165 |

Both runs completed 300 optimizer updates with finite losses/gradients, unchanged
sampled frozen base weights, and 9.386 GiB peak allocated memory on an RTX 4090.
There is no recorded OOM or numerical failure. None of the 300 final primary
test predictions was empty, multiline, or at the token limit. These checks do
not prove the training implementation is perfect, but they make an execution
failure or truncated answers a poor explanation for the main result.

Mean validation association accuracy rose across every epoch:
0%, 9.2%, 30.0%, 50.8%, 63.8%. Epoch 5 was correctly selected using validation;
there is no observed validation plateau. Five epochs therefore do not establish
that a longer run could not improve acquisition. Low teacher-forced training
loss also does not establish accurate free-generation retrieval.

Frozen data checksums, the recorded code fingerprints, both baseline prediction
hashes, and final prediction/selection hashes match the saved run metadata.
This review did not verify adapter weight hashes; those binary files must remain
available in the lab/archive even though they are excluded from Git.

## Interpretation

1. **The role test wording is a confound.** Training/validation ask about dish
   type or classification. The v2 test asks for a "recorded culinary role" or
   a role "assigned" to the dish. In the raw answers, seed 422 calls one pictured
   dish a "Culinary Photographer" rather than its category "Citrus Curd Dessert";
   seed 423 returns "Artisanal Pastry Maker" for the name of a pastry. This is
   evidence of a different interpretation, not simply punctuation differences.
   The v2 wording removed exact prompt overlap but introduced a semantic change.
   For name-to-role, the named entity and facts are unchanged across validation
   and test: the observed accuracy gap cannot be attributed to image variant 4.
   The prompt change is the varying input, but the separate effects of ambiguity
   and unfamiliar phrasing have not been measured in a controlled diagnostic.

2. **Acquisition is also incomplete.** Even validation associations are below
   85% for both seeds, especially name-to-location. Fixing the role wording alone
   would not establish readiness. Image questions receive 180 examples per epoch
   versus 60 text-only questions; each image-conditioned attribute occurs twice
   per entity, versus once for its text-only counterpart. Unequal exposure is a
   plausible contributor, not a demonstrated causal explanation.

3. **Some image associations were learned.** Correct-image location accuracy
   is substantial, no-image accuracy is zero, and swapped-image predictions
   match the donor location at exactly the corresponding correct-image rate.
   Original-target accuracy on swapped images is zero. Because the prompt is
   identical across entities, cyclic swapping also simply permutes the original
   image/location evaluation inputs. It verifies scoring and image dependence
   in conjunction with omission; it is not an independent replication or proof
   of a particular internal storage mechanism.

4. **Zero-shot exact match of 0% does not establish zero prior knowledge.**
   Base answers such as "Dessert" for a detailed pastry label show that ordinary
   food semantics remain available. The long descriptive names/categories and
   establishment-plus-city targets make the benchmark partly a test of precise
   label reproduction. Do not retrospectively loosen exact-match scoring to
   make the completed pilot pass.

The recorded proposal gate, 102/120 attribute answers per seed, fails decisively.
Running unlearning now would conflate forgetting with information never reliably
retrieved in the first place. Current forget/retain group breakdowns are useful
acquisition diagnostics, not unlearning results.

## Proposed next steps, in order

1. **Archive the food pilot unchanged.** Preserve v1/v2, all saved results, model
   revision, software metadata and both selected adapters. The updated gitignore
   usefully retains summaries, raw predictions and logs while excluding weights.
   Record this as a failed acquisition/generalization pilot, not failed unlearning.
   The v2 test has now been inspected; it is no longer an untouched final test for
   subsequent training changes.

2. **Run one bounded diagnostic with the existing adapters.** On the GPU, measure
   free-generation accuracy on training examples, and hold images/names fixed
   while comparing original category wording with the v2 "role" wording on
   validation inputs. Review exact labels versus partial labels and wrong facts.
   No adapter update is necessary. Save this under a new diagnostic directory;
   do not overwrite the official report. This resolves whether poor scores come
   primarily from incomplete acquisition, wording, or both. If feasible, also
   compare seen versus variant-3 images with the same prompt. Mark every reused
   input as development/diagnostic data.

3. **Create a genuinely new v3 benchmark, first at 10 entities.** Proposed design:
   visually distinct, reproducible symbol cards; short pronounceable fictional
   names; one short role label and one short fictional location label per entity.
   Example schema: an emblem named "Neral", role "scout", location "Veyra".
   Assign role/location labels independently of visual appearance and entity
   names, and balance their frequencies so color or shape alone does not define
   an attribute. Do not print names, roles or locations on the images. Keep label
   token lengths reasonably comparable. Freeze mappings and generation seeds.
   Procedural cards are proposed to reduce generation effort and control visual
   variation; this remains a new pilot whose suitability must be tested.

4. **Fix the prompt contract before freezing v3.** Train on multiple clear
   templates per task, always asking for one field and a short answer. If the
   attribute is called role, define it consistently as the assigned fictional
   role in all splits. Validation/test should vary wording while preserving that
   meaning. Reserve a distinct test template family and visual variants. Test
   ordinary wording separately from adversarial or ambiguous wording.

5. **Balance exposure and demonstrate memorization first.** Give all five tasks
   comparable example counts per entity. Keep the current model, pinned revision,
   LoRA rank/targets and seeds 422/423 initially; changing data, model and adapter
   capacity together would obscure the source of improvement. Use training-input
   free-generation checks and validation curves to choose an epoch budget; do not
   treat five epochs as a proven optimum. A reasonable proposed 10-entity debug
   target is at least 95% on seen inputs, followed by the existing 85% association
   gate on held-out inputs. If seen-input retrieval remains poor, debug training
   before generating a larger dataset. This debug target is additional to, not a
   replacement for, the proposal gate.

6. **Scale to a 20-entity final pilot only after the debug pilot works.** Use a
   balanced 4-forget/16-retain assignment, made before examining performance, and
   train both seeds. Include matched retained controls by visual similarity rather
   than shared food semantics. Select the configuration on validation, evaluate
   final test once, and report all five tasks, groups, per-entity scores and both
   seeds. Shared short labels create nonzero chance/prior baselines, so measure
   those explicitly rather than expecting the food pilot's 0% exact-match baseline.
   Do not choose the forget group retrospectively from the easiest entities.

7. **Apply the unchanged gate and then freeze Week 4.** Each seed must reach 85%
   association accuracy; report weak individual routes and groups separately.
   The existing runner's stricter all-task 85% check should remain explicitly
   separate from the proposal's aggregate association gate. Prefer passing all
   tasks for a credible transfer study. If 20 entities cannot pass, keep the
   successful 10-entity pilot as a documented scope reduction or revisit training
   based on development data. Only then begin Week 5 unlearning.

The immediate deliverables are a diagnostic result, the v3 design/specification,
a small balanced debug dataset, and a revised acquisition report. New data and
GPU runs have not been started by this review. The recommendation is to preserve
the research question while simplifying the benchmark, rather than add another
model or unlearning method before acquisition is reliable.
