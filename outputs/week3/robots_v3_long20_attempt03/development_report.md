# Robot acquisition development report

Validation only. These scores do not pass a final-test gate or authorize unlearning.

Selected shared epoch: 17

| Seed | Associations | Image name | Image role | Image station | All five tasks >= gate |
| --- | --- | --- | --- | --- | --- |
| 422 | 95.0% | 85.0% | 85.0% | 95.0% | True |
| 423 | 96.2% | 90.0% | 95.0% | 90.0% | True |

Per-entity, route, attribute and forget/retain scores and all epoch curves are in development_report.json.
Use these results to choose a configuration. A new held-out image variant and wording family must be frozen for a fresh final run; do not reuse inspected v3 eval as a fresh test.
