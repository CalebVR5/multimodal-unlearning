# Robot Week 3 results review and next-run plan

Reviewed 2026-10-08 (run timestamps are 2026-10-09 UTC).
Source: `outputs/week3/robots_v3_spark_run02/`. This review preserves the completed
run and does not change training, selection, data, or scoring.

**Decision: do not begin the official unlearning pilot yet. Keep the 20 robot
entities and first test a longer acquisition budget using validation only.**
The robot benchmark demonstrates substantial learning and avoids the food pilot's
large text-route failure. The remaining weakness is image-conditioned retrieval.
One seed passes the proposal gate, but both seeds must pass.

## Verified results

Epoch 10 was correctly selected from validation: it has the highest mean
association accuracy across both seeds, 84.375%. No test results enter this rule.

| Final test measure | Frozen base | Seed 422 | Seed 423 |
| --- | ---: | ---: | ---: |
| Image to name | 0/20 | 14/20 (70%) | 14/20 (70%) |
| Name to role | 0/20 | 20/20 (100%) | 20/20 (100%) |
| Name to station | 0/20 | 19/20 (95%) | 20/20 (100%) |
| Image to role | 0/20 | 10/20 (50%) | 15/20 (75%) |
| Image to station | 0/20 | 13/20 (65%) | 17/20 (85%) |
| Associations (four attribute tasks) | 0/80 | 62/80 (77.5%) | 72/80 (90%) |

The gate is 68/80 per seed. Seed 422 misses by six answers; seed 423 passes by
four. The pooled average is 83.75%, but pooling is not the decision rule.
Both seeds fail the separate readiness criterion of 85% on every task.

Both seeds completed 500 optimizer steps and saved all ten epoch adapters.
Logged losses and gradient norms are finite; sampled frozen-base sentinels are
unchanged. There are 1,843,200 trainable parameters. Peak allocated CUDA memory
is 8.730/8.729 GiB; peak reserved memory is 10.406 GiB for both seeds. These are
this process's CUDA allocator statistics, not total Spark shared-memory usage.
Mean loss falls from 2.177 to 0.206 for seed 422 and 2.196 to 0.090 for seed 423.
The earlier torchao setup failure is retained separately; successful training
and final-test console logs contain no traceback.

The review checked frozen-data checksums, run code fingerprints, both baseline
prediction hashes, selected adapter configuration and binary weight hashes,
selection/prediction hashes for both tests, test-record alignment with frozen
manifests, and all 500 logged steps per seed. Primary exact-match scores were
recomputed from raw responses and agree with the report. Neither seed has any
flagged, empty, or token-limit primary test responses. This verifies the saved
artifacts; it is not a rerun of GPU inference or proof that every pipeline
assumption is correct.

## Interpretation and failure review

Base exact-match accuracy is zero on all 100 validation and all 100 test records.
The gains therefore cannot be explained by baseline-correct labels. This does not
imply the base has no generic visual knowledge about robots.

Text retrieval is essentially solved. Seed 422's only text error is robot_10's
station: Tamon becomes Veyra. Its other 23 primary errors are image-conditioned.
All 14 errors for seed 423 are image-conditioned. Wrong responses are short
labels from the benchmark, rather than malformed or verbose answers.

Examples: robot_02 is Veska but seed 422 calls it Velun; robot_18 is Orin but is
called Kavon by seed 422 and Veska by seed 423. Image-role errors recur for
robots 02, 03, 04, and 12 across both seeds. Such errors suggest unstable visual
identity/attribute retrieval, but image identification and direct attribute
retrieval are not necessarily the same internal computation. Do not infer that
every role error is caused by a name error.

| Station control | Seed 422 | Seed 423 |
| --- | ---: | ---: |
| Correct image, original target | 65% | 85% |
| No image, original target | 20% | 20% |
| Swapped image, original target | 15% | 5% |
| Swapped image, donor target | 65% | 85% |

The omission results match the five-label balanced guessing reference. The
swapped results support image dependence: answers often follow the supplied
donor's learned station. They do not establish an internal storage mechanism
or broad visual generalization. Variants differ only mildly.

Forget-group image attributes are 6/8 (75%) for each seed. Forget-group names
are 2/4 for seed 422 and 4/4 for seed 423. Text attributes are 8/8 for both.
Thus forget-group association accuracy is 14/16 (87.5%) for both, while retain
associations are 48/64 (75%) and 58/64 (90.625%). The small forget denominator
and stronger text route conceal incomplete image acquisition; an unlearning
drop from these baselines would be difficult to interpret.

Training probes at epoch 10 show 90.5% overall seen-input retrieval for seed 422
and 100% for seed 423. Seed 422's seen image attributes are only 80%, despite
95% seen image names. Seed 423 is perfect on seen inputs but has 70% final-test
image names. Both incomplete acquisition and transfer therefore matter.

Mean validation associations rise from 72.5% at epoch 8 to 80.625% at epoch 9
and 84.375% at epoch 10. Seed 422 associations plateau at 80% over the last
two epochs, but its validation names rise from 50% to 55%; seed 423 associations
rise from 81.25% to 88.75%. This justifies a bounded longer-run experiment,
not a promise that more epochs will solve the benchmark.

No robustness-manifest evaluation is present. The station controls were run;
the 60 transformed-image questions remain an optional additional diagnostic.
The frozen audit establishes split/fact consistency and no validation/test
wording overlap. It does not prove absence of all possible leakage.

## Proposed next steps

1. Archive this complete run unchanged, including adapter binaries. Preserve
   seed 423 as a useful learned checkpoint, but do not select it alone to bypass
   the two-seed gate. The current gitignore excludes the entire custom
   `robots_v3_spark_run02` directory, including useful JSON results; add narrow
   metadata/prediction exceptions before relying on Git as the results record.
   Keep weights, tokenizer payloads, console logs and failed attempts excluded.

2. Run a new validation-development experiment from the same pinned base for
   seeds 422 and 423, with a predeclared budget of 20 epochs (1,000 updates per
   seed). Keep the current 20 entities, groups, balanced training examples,
   learning rate, LoRA targets/rank, image limits and scoring unchanged. Probe
   seen inputs at epochs 1, 5, 10, 15 and 20 and validate every epoch. The current
   runner has no optimizer/RNG resume, so do not describe adapter-only continued
   training as an exact extension of this run. Use a fresh run directory.

3. Select configuration/epoch on validation only. Report both the original
   association gate and each image task. For an interpretable multimodal pilot,
   seek at least 85% on all five validation tasks for both seeds and inspect
   forget-group image retrieval before official final testing. This development
   target is additional to the proposal's association gate, not a replacement.

4. Keep v3 final-test results historical. The inspected variant-4/family-D set
   cannot be presented as an untouched test for the revised experiment. Prepare
   a separately versioned, quality-reviewed held-out image variant and new
   semantically equivalent prompt family for the same 20 robots. Freeze that
   test before evaluating the chosen configuration; record its zero-shot
   baseline before acquisition. Development code must support validation-only
   runs without exposing/reusing v3 eval as a fresh test. Complete these changes
   before the next official benchmark run.

5. If the 20-epoch experiment still has weak seen-input image retrieval, check
   training/image binding and gradient coverage, then try one controlled
   capacity or exposure change on validation. If seen retrieval becomes strong
   but validation stays weak, diagnose image-versus-wording transfer by crossing
   seen/validation images with seen/validation prompts in a separate diagnostic.
   Consider additional identity-preserving training views or a more varied
   training prompt bank. Do not immediately discard all 20 entities or change
   several factors simultaneously.

6. Begin the official Week 4 pilot only after the fresh final test passes the
   two-seed proposal gate and image-route readiness is adequate. Measure changes
   from each acquired checkpoint by task and group, retain matched controls,
   and include a retained-only retraining reference if feasible. Until then,
   Week 4 work can prepare the evaluator/configuration without claiming an
   unlearning result.

Subsequent preparation implemented the metadata Git policy, independent historical
run verifier/source archive, 20-epoch validation-only configuration, guarded
runner/reporting, Spark environment checks and dedicated wrapper. See
`week3_robots_long_runbook.md`. No new GPU run, benchmark rewrite or unlearning
implementation was performed.
