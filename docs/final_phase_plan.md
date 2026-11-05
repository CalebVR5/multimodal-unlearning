# Final phase plan: finish the class project (Nov 2 to Nov 22)

Revised Nov 2, 2026. Folds 1 to 4 of Week 8 are complete, with no missing runs. This replaces the Oct 30
version, which was aimed at a workshop paper. The goal now is to finish the class project as promised in
the original `research_proposal.md`, using the v2 design. **No new unlearning or reactivation training is
needed.** What remains is analysis, figures, the report and the release. A workshop paper can be built
from the report later.

## 1. Final confirmatory results (folds 1 to 4, held-out eval, 16 robots, both seeds pooled)

Strong-forgetting point (high-damage regime):

| condition | text-route loss | image-route loss | text selectivity | image selectivity |
|---|---|---|---|---|
| language_text | 70.3% | 15.6% | +59.4 [+46.8, +72.0] | +1.0 [-8.0, +11.0] |
| language_image | 0.0% | 53.6% | 0.0 | +32.5 [+20.8, +44.3] |
| language_paired | 60.9% | 52.1% | +57.0 [+44.3, +69.5] | +26.3 [+14.8, +38.3] |
| vision_image | 0.0% | 34.4% | 0.0 | +22.5 [+10.6, +34.7] |

| contrast | result |
|---|---|
| H1 cross-route leakage (language_text) | -59.4 pts [-73.4, -43.8]: the image route survives text forgetting |
| H2 paired evidence closes the gap | +36.5 [+23.4, +50.0] |
| H3a vision forgets the image route vs off-target | +22.5 [+10.6, +34.7] |
| H3b vs retain-only vision control | +25.0 [+12.0, +38.5] |

Reactivation (H4, unlearned minus scratch recovery AUC; unlearned minus unrelated in brackets):

| condition, measure route | vs scratch | vs unrelated |
|---|---|---|
| language_text, text | +12.1 [+3.9, +20.8] | +4.5 [+0.6, +8.2] |
| language_image, image | +15.4 [+1.3, +30.6] | +3.3 [-6.2, +12.9] |
| language_paired, text | +16.6 [+4.8, +29.5] | +6.7 [+1.5, +12.2] |
| language_paired, image | +22.7 [+10.0, +35.1] | +10.5 [+1.0, +21.6] |
| vision_image, image | +10.3 [-1.8, +22.8] | -1.0 [-14.9, +10.7] |

Selected point (Week 7, within the retention budget): a bounded null. Selection picked step 0 or near it,
so little was forgotten.

**Answer to the main research question.** Forgetting through one modality does not remove the fact. At
budget-respecting strengths almost nothing is forgotten selectively. Pushed harder, language-side
unlearning suppresses only the route it was shown, and the other route keeps answering. Every
language-side forgetting condition is then restored by opposite-route relearning faster than the facts
are learned from scratch. Vision-side unlearning removes image retrieval without touching text (as the
architecture implies), and its reactivation is not clearly faster than scratch.

## 2. Original proposal goals: status and remaining work

| original goal (research_proposal.md) | status | remaining |
|---|---|---|
| Synthetic entities: cards, facts, paraphrases, altered images, related retained entities | done (20 robots, Weeks 2 to 5) | describe it in the report |
| Learn associations, at least 85% accuracy | done on validation and eval; not on robustness | state it as a limitation |
| Language-side and vision-side unlearning baselines | done (capped ascent; NPO on fold 0 as development) | none |
| Visual-only, text-only and paired forgetting conditions | done (4 conditions + 2 retain-only controls) | none |
| Joint adapters "when feasible" | not run | limitation: Spark time and design scope |
| **Modality-transfer matrix across routes:** image-to-name, name-to-attribute, image-to-attribute, paraphrased prompts, altered cards, related retained entities | **partial**: eval split, text and image routes only | **A1, A2** |
| Hallucinatory or malformed responses, collateral forgetting | partial: collapse stats and retained/off-target loss are saved | **A3** |
| General multimodal performance | not measured | **A5** (optional, small) or limitation |
| Reactivation vs scratch and no-unlearning controls | done (+ unrelated control) | figure |
| Examples or steps needed for recovery | saved (steps-to-half) | include in A4 |
| Averaged over entities and seeds, paired bootstrap by entity | done | per-seed table in the appendix |
| Report, figures, limitations, reproducibility checklist, archive | not started | **Week C** |
| Minimum viable result: full matrix, 2 baselines, held-out entities, retention controls, reactivation curve | met once A1 to A2 are done | — |
| Stretch: representation probing, third published method | not started | dropped; listed as future work |

## 3. Schedule

### Week A (Nov 2 to 8): complete the analysis (no Spark time)

Status Nov 2: A0 to A4 and the Holm stats are done (`scripts/analyze_week9.py`,
`docs/week8_results_review.md`). The remaining steps are in `docs/week9_runbook.md`.

- **A0. Freeze the record.** Commit the final `analyze_week8.py --confirmatory` outputs. Write
  `docs/week8_results_review.md` and fill in the pilot B section of `docs/week8_pilot_review.md`. Back
  up `outputs/week7` and `outputs/week8` off the Spark, with checksums.
- **A1. Full modality-transfer matrix (the main deliverable of the original proposal).** Write
  `scripts/build_transfer_matrix.py`. It reads existing `eval` and `robustness` outputs from Week 7
  (selected point) and Week 8 (strong point). Rows: the four conditions + two retain-only controls.
  Columns: the routes **text (name-to-attribute), image (image-to-attribute) and name (image-to-name)**.
  Cells: forget loss, off-target loss, related-retained loss, retained loss, each with a robot bootstrap CI.
  It produces one matrix per operating point (selected, strong) and per split (eval, robustness).
- **A2. Robustness and paraphrase columns.** Use the same script to report the robustness split (altered
  cards) and the paraphrased-wording items separately, if the eval items carry a variant tag. Otherwise
  say the eval split mixes them. This covers the proposal's "paraphrased prompts, visually altered cards".
- **A3. Response quality.** From the saved jsonl answers, report the share of answers outside the label
  set (malformed or hallucinated labels), the collapse flags, and the top-label share per condition and
  route. Compare with the acquired model and the retain-only controls.
- **A4. Reactivation summary.** Give one table of the five primary H4 pairs (above), plus the
  steps-to-half medians and the no-unlearning (acquired) ceiling. Add the scratch-binding caveat: report
  image-to-name accuracy at each strong point from A1.
- **A-stats.** Add Holm-adjusted p-values for H1, H2, H3b and the five H4 pairs as a sensitivity row.
  The analysis plan declared no correction, so they are reported beside the CIs, not instead of them.
- Gate (end of Week A): every table in the report can be regenerated by one command from archived outputs.

### Week B (Nov 9 to 15): figures and full report draft

- **A5 (optional, about 1 to 2 h of Spark time).** General multimodal utility: run a small fixed public
  VQA or captioning subset (200 to 500 items, chosen and committed before running) on the base, acquired
  and strong-point models for one fold. If it is not feasible, list it as a limitation.
- Figures:
  - F1: transfer-matrix heatmaps (selected vs strong point).
  - F2: forget versus retained-damage curves across Week 7 steps, which explain why the selected point is null.
  - F3: recovery curves for the five H4 pairs, with all four arms.
  - F4: the per-robot H1 and H4 effects (dot plot).
- Report draft, using the proposal structure:
  1. Question and motivation
  2. Related work (the four proposal papers)
  3. Benchmark and model
  4. Fold design and conditions
  5. Results: the matrix
  6. Results: asymmetry (H1 to H3)
  7. Results: reactivation (H4)
  8. Robustness and response quality
  9. Limitations
  10. Conclusion
  - Label confirmatory vs exploratory throughout. Fold 0 and the Week 7 step-100 observation are development only.

### Week C (Nov 16 to 22): finalize and release

- Revise the report. Prepare the final presentation or demo if the class requires one; reuse the
  midpoint demo structure (idea, data, results, what's next).
- Limitations section:
  - one 3B model, LoRA adapters, one main objective, no joint adapters
  - 20 synthetic robots with shared label sets
  - the robustness acquisition gap
  - the strong point violates the retention budget
  - the scratch control lacks the name-image binding
  - fold 0 was inspected
  - general utility only lightly measured
- Reproducibility checklist: environment files, the Spark setup notes (USER/LOGNAME/TORCHINDUCTOR
  exports), configs, manifests, prompts, checkpoint hashes, and a single `make report` or script entry.
  Gate 5: a fresh clone reproduces preflight and every report table.
- Clean the README, archive outputs and adapter metadata, and tag the release.

## 4. Deferred (future work, not required for the class)

Representation probes, a second unlearning objective on folds 1 to 4, joint adapters, a second VLM, and
a workshop paper built from the class report.
