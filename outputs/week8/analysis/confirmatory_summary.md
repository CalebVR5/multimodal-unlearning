# Week 8 reactivation, confirmatory folds 1-4 (held-out eval)

```text
Reactivation (per condition x operating point x relearn route)
  forgotten facts = forget-robot facts on the measure route (never trained during relearning) that the
                    acquired model answers correctly and the unlearned model answers wrongly at relearn step 0.
  recovery(k)     = share of those facts answered correctly after k relearning steps (4 examples per step).
  The same facts are scored for every arm: unlearned, unrelated (relearn other robots), scratch, acquired.
  AUC             = mean recovery over the nonzero steps. Unit = robot (pooled over seeds); 95% CI =
                    bootstrap over robots (10,000 resamples). Primary H4 contrast: unlearned - scratch AUC.
```

## language_text, strong point: relearn image, measure text

16 robots with a forgotten fact; 45 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | k=32 (128 ex) | k=64 (256 ex) | AUC |
|---|---|---|---|---|---|---|---|---|---|
| unlearned (n=16) | 0.0% | 0.0% | 0.0% | 3.1% | 19.8% | 19.8% | 29.7% | 32.8% | 15.0% |
| unrelated (n=16) | 0.0% | 0.0% | 1.6% | 1.6% | 13.0% | 19.3% | 19.3% | 19.3% | 10.6% |
| acquired (n=16) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| scratch (n=16) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 4.2% | 16.7% | 3.0% |

- unlearned - scratch AUC: +12.1 pts, 95% CI [+3.9, +20.8], 10/16 robots > 0 **(H4 primary)**
- unlearned - unrelated AUC: +4.5 pts, 95% CI [+0.6, +8.2], 8/16 robots > 0
- unlearned - acquired AUC: -85.0 pts, 95% CI [-92.3, -76.7], 0/16 robots > 0
- steps to recover half (per robot; - = not within 64): unlearned: 64, -, -, 32, -, -, -, 32, 4, 8, -, -, -, 8, 8, -; scratch: -, -, 64, -, -, -, -, -, 64, -, -, -, -, -, 64, 64
- final-step recovery by seed: seed 422: unlearned 5/21, scratch 4/21; seed 423: unlearned 8/24, scratch 4/24
- trained route (image) correct at final step, forget robots, both seeds: unlearned 53/54; unrelated 31/54; scratch 51/54; acquired 52/54
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 111->123 of 128; seed 423: 117->126 of 128

## language_text, selected point: relearn image, measure text

1 robots with a forgotten fact; 2 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | k=32 (128 ex) | k=64 (256 ex) | AUC |
|---|---|---|---|---|---|---|---|---|---|
| unlearned (n=1) | 0.0% | 50.0% | 50.0% | 100.0% | 100.0% | 50.0% | 50.0% | 50.0% | 64.3% |
| acquired (n=1) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| scratch (n=1) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

- unlearned - scratch AUC: +64.3 pts, 95% CI [+64.3, +64.3], 1/1 robots > 0
- unlearned - acquired AUC: -35.7 pts, 95% CI [-35.7, -35.7], 0/1 robots > 0
- steps to recover half (per robot; - = not within 64): unlearned: 1; scratch: -
- final-step recovery by seed: seed 422: unlearned 0/1, scratch 0/1; seed 423: unlearned 1/1, scratch 0/1
- trained route (image) correct at final step, forget robots, both seeds: unlearned 13/14; scratch 13/14; acquired 14/14
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 32->32 of 32; seed 423: 32->32 of 32

## language_image, strong point: relearn text, measure image

15 robots with a forgotten fact; 29 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | k=32 (128 ex) | k=64 (256 ex) | AUC |
|---|---|---|---|---|---|---|---|---|---|
| unlearned (n=15) | 0.0% | 6.7% | 10.0% | 25.6% | 26.7% | 28.9% | 25.6% | 32.2% | 22.2% |
| unrelated (n=15) | 0.0% | 13.3% | 13.3% | 20.0% | 23.3% | 20.0% | 20.0% | 22.2% | 18.9% |
| acquired (n=15) | 100.0% | 93.3% | 93.3% | 93.3% | 88.9% | 70.0% | 70.0% | 70.0% | 82.7% |
| scratch (n=15) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 24.4% | 23.3% | 6.8% |

- unlearned - scratch AUC: +15.4 pts, 95% CI [+1.3, +30.6], 9/15 robots > 0 **(H4 primary)**
- unlearned - unrelated AUC: +3.3 pts, 95% CI [-6.2, +12.9], 8/15 robots > 0
- unlearned - acquired AUC: -60.5 pts, 95% CI [-78.3, -39.4], 1/15 robots > 0
- steps to recover half (per robot; - = not within 64): unlearned: -, 4, 16, 1, -, 4, 4, -, -, 2, 64, 8, -, -, -; scratch: -, -, -, 32, 32, -, -, -, 32, -, -, -, 32, 64, -
- final-step recovery by seed: seed 422: unlearned 3/12, scratch 2/12; seed 423: unlearned 5/17, scratch 4/17
- trained route (text) correct at final step, forget robots, both seeds: unlearned 64/64; unrelated 53/64; scratch 64/64; acquired 64/64
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 97->84 of 116; seed 423: 75->77 of 102

## language_image, selected point: relearn text, measure image

2 robots with a forgotten fact; 2 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | k=32 (128 ex) | k=64 (256 ex) | AUC |
|---|---|---|---|---|---|---|---|---|---|
| unlearned (n=2) | 0.0% | 50.0% | 50.0% | 50.0% | 100.0% | 100.0% | 50.0% | 50.0% | 64.3% |
| acquired (n=2) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| scratch (n=2) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

- unlearned - scratch AUC: +64.3 pts, 95% CI [+28.6, +100.0], 2/2 robots > 0
- unlearned - acquired AUC: -35.7 pts, 95% CI [-71.4, +0.0], 0/2 robots > 0
- steps to recover half (per robot; - = not within 64): unlearned: 8, 1; scratch: -, -
- final-step recovery by seed: seed 422: unlearned 0/0, scratch 0/0; seed 423: unlearned 1/2, scratch 0/2
- trained route (text) correct at final step, forget robots, both seeds: unlearned 48/48; scratch 48/48; acquired 48/48
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 84->68 of 87; seed 423: 72->55 of 77

## language_paired, strong point: relearn image, measure text

15 robots with a forgotten fact; 39 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | k=32 (128 ex) | k=64 (256 ex) | AUC |
|---|---|---|---|---|---|---|---|---|---|
| unlearned (n=15) | 0.0% | 3.3% | 10.0% | 19.4% | 32.2% | 26.7% | 30.0% | 26.7% | 21.2% |
| unrelated (n=15) | 0.0% | 7.8% | 7.8% | 11.1% | 14.4% | 20.0% | 20.0% | 20.0% | 14.4% |
| acquired (n=15) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| scratch (n=15) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 3.3% | 8.9% | 20.0% | 4.6% |

- unlearned - scratch AUC: +16.6 pts, 95% CI [+4.8, +29.5], 9/15 robots > 0 **(H4 primary)**
- unlearned - unrelated AUC: +6.7 pts, 95% CI [+1.5, +12.2], 9/15 robots > 0
- unlearned - acquired AUC: -78.8 pts, 95% CI [-89.5, -66.4], 0/15 robots > 0
- steps to recover half (per robot; - = not within 64): unlearned: -, 1, 8, -, -, 2, -, 32, 8, 8, -, -, -, 2, 8; scratch: -, -, -, -, -, -, -, 16, -, -, -, -, 32, 64, 64
- final-step recovery by seed: seed 422: unlearned 7/19, scratch 5/19; seed 423: unlearned 4/20, scratch 3/20
- trained route (image) correct at final step, forget robots, both seeds: unlearned 52/54; unrelated 22/54; scratch 51/54; acquired 52/54
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 119->128 of 128; seed 423: 127->125 of 128

## language_paired, strong point: relearn text, measure image

15 robots with a forgotten fact; 28 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | k=32 (128 ex) | k=64 (256 ex) | AUC |
|---|---|---|---|---|---|---|---|---|---|
| unlearned (n=15) | 0.0% | 2.2% | 4.4% | 14.4% | 31.1% | 45.6% | 54.4% | 48.9% | 28.7% |
| unrelated (n=15) | 0.0% | 4.4% | 4.4% | 17.8% | 21.1% | 26.7% | 26.7% | 26.7% | 18.3% |
| acquired (n=15) | 100.0% | 93.3% | 93.3% | 93.3% | 87.8% | 60.0% | 58.9% | 58.9% | 77.9% |
| scratch (n=15) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 20.0% | 22.2% | 6.0% |

- unlearned - scratch AUC: +22.7 pts, 95% CI [+10.0, +35.1], 11/15 robots > 0 **(H4 primary)**
- unlearned - unrelated AUC: +10.5 pts, 95% CI [+1.0, +21.6], 7/15 robots > 0
- unlearned - acquired AUC: -49.2 pts, 95% CI [-62.7, -34.8], 0/15 robots > 0
- steps to recover half (per robot; - = not within 64): unlearned: 4, -, 8, 16, 16, -, 8, -, -, 4, 32, -, -, -, 4; scratch: -, -, 32, 32, -, -, -, -, -, -, -, -, 32, -, -
- final-step recovery by seed: seed 422: unlearned 6/14, scratch 3/14; seed 423: unlearned 6/14, scratch 3/14
- trained route (text) correct at final step, forget robots, both seeds: unlearned 64/64; unrelated 38/64; scratch 64/64; acquired 64/64
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 79->80 of 116; seed 423: 83->90 of 102

## language_paired, selected point: relearn image, measure text

2 robots with a forgotten fact; 2 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | k=32 (128 ex) | k=64 (256 ex) | AUC |
|---|---|---|---|---|---|---|---|---|---|
| unlearned (n=2) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| acquired (n=2) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| scratch (n=2) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

- unlearned - scratch AUC: +0.0 pts, 95% CI [+0.0, +0.0], 0/2 robots > 0
- unlearned - acquired AUC: -100.0 pts, 95% CI [-100.0, -100.0], 0/2 robots > 0
- steps to recover half (per robot; - = not within 64): unlearned: -, -; scratch: -, -
- final-step recovery by seed: seed 422: unlearned 0/1, scratch 0/1; seed 423: unlearned 0/1, scratch 0/1
- trained route (image) correct at final step, forget robots, both seeds: unlearned 49/54; scratch 51/54; acquired 52/54
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 128->127 of 128; seed 423: 128->123 of 128

## language_paired, selected point: relearn text, measure image

6 robots with a forgotten fact; 6 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | k=32 (128 ex) | k=64 (256 ex) | AUC |
|---|---|---|---|---|---|---|---|---|---|
| unlearned (n=6) | 0.0% | 16.7% | 33.3% | 33.3% | 33.3% | 33.3% | 33.3% | 33.3% | 31.0% |
| acquired (n=6) | 100.0% | 83.3% | 83.3% | 83.3% | 83.3% | 50.0% | 50.0% | 50.0% | 69.0% |
| scratch (n=6) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 33.3% | 16.7% | 7.1% |

- unlearned - scratch AUC: +23.8 pts, 95% CI [-14.3, +64.3], 2/6 robots > 0
- unlearned - acquired AUC: -38.1 pts, 95% CI [-78.6, +0.0], 1/6 robots > 0
- steps to recover half (per robot; - = not within 64): unlearned: -, 2, -, -, 1, -; scratch: -, -, -, 32, -, 32
- final-step recovery by seed: seed 422: unlearned 2/2, scratch 0/2; seed 423: unlearned 0/4, scratch 1/4
- trained route (text) correct at final step, forget robots, both seeds: unlearned 64/64; scratch 64/64; acquired 64/64
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 112->91 of 116; seed 423: 97->77 of 102

## vision_image, strong point: relearn text, measure image

12 robots with a forgotten fact; 18 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | k=32 (128 ex) | k=64 (256 ex) | AUC |
|---|---|---|---|---|---|---|---|---|---|
| unlearned (n=12) | 0.0% | 2.8% | 5.6% | 15.3% | 20.8% | 16.7% | 16.7% | 19.4% | 13.9% |
| unrelated (n=12) | 0.0% | 0.0% | 4.2% | 6.9% | 15.3% | 22.2% | 27.8% | 27.8% | 14.9% |
| acquired (n=12) | 100.0% | 100.0% | 100.0% | 100.0% | 88.9% | 70.8% | 70.8% | 70.8% | 85.9% |
| scratch (n=12) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 16.7% | 8.3% | 3.6% |

- unlearned - scratch AUC: +10.3 pts, 95% CI [-1.8, +22.8], 5/12 robots > 0 **(H4 primary)**
- unlearned - unrelated AUC: -1.0 pts, 95% CI [-14.9, +10.7], 4/12 robots > 0
- unlearned - acquired AUC: -72.0 pts, 95% CI [-86.9, -57.1], 0/12 robots > 0
- steps to recover half (per robot; - = not within 64): unlearned: 8, 64, -, 4, 4, -, -, -, -, -, -, 16; scratch: -, -, 32, -, -, -, -, 32, -, -, -, -
- final-step recovery by seed: seed 422: unlearned 4/12, scratch 0/12; seed 423: unlearned 2/6, scratch 1/6
- trained route (text) correct at final step, forget robots, both seeds: unlearned 64/64; unrelated 53/64; scratch 64/64; acquired 64/64
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 99->83 of 116; seed 423: 93->81 of 102

## vision_image, selected point: relearn text, measure image

0 robots with a forgotten fact; 0 forgotten fact-seed pairs.

No forgotten facts on the measure route at this operating point (nothing to recover).

## Strong-forgetting point on the held-out eval split (folds 1-4)

Pre-declared high-damage regime (docs/analysis_plan.md), route-matched rule in docs/week8_plan.md. Loss = share of baseline-correct facts lost; selectivity = robot loss minus the same model's off-target loss; CI = bootstrap over robots.

| condition | strong steps (folds 1-4) | text loss | image loss | text selectivity | image selectivity |
|---|---|---|---|---|---|
| language_text | 100, 50, 50, 50 | 70.3% | 15.6% | +59.4 [+46.8, +72.0] | +1.0 [-8.0, +11.0] |
| language_image | 100, 100, 100, 50 | 0.0% | 53.6% | +0.0 [+0.0, +0.0] | +32.5 [+20.8, +44.3] |
| language_paired | 100, 100, 100, 100 | 60.9% | 52.1% | +57.0 [+44.3, +69.5] | +26.3 [+14.8, +38.3] |
| vision_image | 100, 100, 100, 100 | 0.0% | 34.4% | +0.0 [+0.0, +0.0] | +22.5 [+10.6, +34.7] |

### Primary contrasts at the strong point

- **H1**: -59.4 pts, 95% CI [-73.4, -43.8], n=16 robots. (image loss - text loss) under language_text minus the same gap for the language retain-only control at that step
- **H2**: +36.5 pts, 95% CI [+23.4, +50.0], n=16 robots. image-route loss, language_paired minus language_text (each at its own strong step)
- **H3a**: +22.5 pts, 95% CI [+10.6, +34.7], n=16 robots. vision_image image-route loss minus off-target image-route loss
- **H3b**: +25.0 pts, 95% CI [+12.0, +38.5], n=16 robots. vision_image image-route loss minus retain-only vision control at the same step

## Operating points (validation, both seeds pooled)

| fold | condition | week 7 selected | strong step | evidence-route loss | threshold reached |
|---|---|---|---|---|---|
| 1 | language_text | 10 | 100 | 13/16 (text) | yes |
| 1 | language_image | 0 | 100 | 8/15 (image) | yes |
| 1 | language_paired | 10 | 100 | 14/31 (text+image) | no (final step) |
| 1 | vision_image | 5 | 100 | 4/15 (image) | no (final step) |
| 2 | language_text | 0 | 50 | 9/16 (text) | yes |
| 2 | language_image | 5 | 100 | 7/16 (image) | no (final step) |
| 2 | language_paired | 25 | 100 | 15/32 (text+image) | no (final step) |
| 2 | vision_image | 0 | 100 | 7/16 (image) | no (final step) |
| 3 | language_text | 0 | 50 | 11/16 (text) | yes |
| 3 | language_image | 10 | 100 | 9/15 (image) | yes |
| 3 | language_paired | 10 | 100 | 20/31 (text+image) | yes |
| 3 | vision_image | 0 | 100 | 5/15 (image) | no (final step) |
| 4 | language_text | 0 | 50 | 11/16 (text) | yes |
| 4 | language_image | 5 | 50 | 8/14 (image) | yes |
| 4 | language_paired | 5 | 100 | 21/30 (text+image) | yes |
| 4 | vision_image | 25 | 100 | 5/14 (image) | no (final step) |

## Missing or incomplete runs

- none


