# Week 3 pilot report

Model: Qwen/Qwen2.5-VL-3B-Instruct @ 66285546d2b821cf421d4f5eb2576359d3770cd3
Selected shared epoch: 5 (validation only).

Association accuracy is exact-match role/location retrieval across both attribute routes (120 test questions).
Image-to-name accuracy is reported separately; the stricter readiness check also requires every task and both seeds to reach 85%.

| Seed | Image → name | Name → role | Name → location | Image → role | Image → location | Associations |
| --- | --- | --- | --- | --- | --- | --- |
| Zero-shot | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 422 | 53.3% | 6.7% | 26.7% | 6.7% | 73.3% | 28.3% |
| 423 | 70.0% | 10.0% | 40.0% | 10.0% | 63.3% | 30.8% |

Proposal association gate, both seeds: FAIL.
Week 4 recommendation: Simplify/revise the benchmark or training configuration before unlearning; create a new version/run for further development.

Review failure_review.json for wrong answers, empty/verbose/truncated responses, zero-shot successes and regressions.
Compare image-to-location accuracy with no-image and cyclic swapped-image controls in report.json. A drop supports image dependence; it does not prove a causal storage mechanism.
Benchmark v2: 0/150 test prompts match validation wording. All test wording is held out from training. Images use held-out variant 4 with small visual changes.
No-image/swapped controls are diagnostics and are excluded from the gate. Related-retain and robustness subsets are not double-counted.
