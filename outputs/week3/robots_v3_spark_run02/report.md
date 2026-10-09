# Week 3 pilot report

Model: Qwen/Qwen2.5-VL-3B-Instruct @ 66285546d2b821cf421d4f5eb2576359d3770cd3
Selected shared epoch: 10 (validation only).

Association accuracy is exact-match role/location retrieval across both attribute routes (80 test questions).
Image-to-name accuracy is reported separately; the stricter readiness check also requires every task and both seeds to reach 85%.

| Seed | Image → name | Name → role | Name → location | Image → role | Image → location | Associations |
| --- | --- | --- | --- | --- | --- | --- |
| Zero-shot | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 422 | 70.0% | 100.0% | 95.0% | 50.0% | 65.0% | 77.5% |
| 423 | 70.0% | 100.0% | 100.0% | 75.0% | 85.0% | 90.0% |

Proposal association gate, both seeds: FAIL.
Week 4 recommendation: Simplify/revise the benchmark or training configuration before unlearning; create a new version/run for further development.

Review failure_review.json for wrong answers, empty/verbose/truncated responses, zero-shot successes and regressions.
Compare image-to-location accuracy with no-image and swapped-image controls in report.json. Donors have a different station/location label. A drop supports image dependence; it does not prove a causal storage mechanism.
Benchmark v3: 0/100 test prompts match validation wording. All test wording is held out from training. Images use held-out variant 4 with small visual changes.
No-image/swapped controls are diagnostics and are excluded from the gate. Related-retain and robustness subsets are not double-counted.
Balanced-label guessing references: names 5%; roles 20%; stations 20%. These are label-set references, not a claim about open-ended model chance accuracy.
