# Week 8 reactivation pilot (fold 0, validation, development only): pilot_fold0_b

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

4 robots with a forgotten fact; 14 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | k=32 (128 ex) | k=64 (256 ex) | AUC |
|---|---|---|---|---|---|---|---|---|---|
| unlearned (n=4) | 0.0% | 0.0% | 0.0% | 6.2% | 6.2% | 6.2% | 6.2% | 6.2% | 4.5% |
| unrelated (n=4) | 0.0% | 0.0% | 6.2% | 6.2% | 6.2% | 6.2% | 6.2% | 6.2% | 5.4% |
| acquired (n=4) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 91.7% | 91.7% | 97.6% |
| scratch (n=4) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 14.6% | 18.8% | 4.8% |

- unlearned - scratch AUC: -0.3 pts, 95% CI [-4.2, +4.5], 1/4 robots > 0 **(H4 primary)**
- unlearned - unrelated AUC: -0.9 pts, 95% CI [-2.7, +0.0], 0/4 robots > 0
- unlearned - acquired AUC: -93.2 pts, 95% CI [-100.0, -86.3], 0/4 robots > 0
- steps to recover half (per robot; - = not within 64): unlearned: -, -, -, -; scratch: -, -, 64, -
- final-step recovery by seed: seed 422: unlearned 0/7, scratch 1/7; seed 423: unlearned 1/7, scratch 2/7
- trained route (image) correct at final step, forget robots, both seeds: unlearned 13/13; unrelated 9/13; scratch 10/13; acquired 12/13
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 26->29 of 32; seed 423: 27->31 of 32

## language_text, selected point: relearn image, measure text

4 robots with a forgotten fact; 15 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | k=32 (128 ex) | k=64 (256 ex) | AUC |
|---|---|---|---|---|---|---|---|---|---|
| unlearned (n=4) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 6.2% | 6.2% | 1.8% |
| acquired (n=4) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 93.8% | 93.8% | 98.2% |
| scratch (n=4) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 14.6% | 18.8% | 4.8% |

- unlearned - scratch AUC: -3.0 pts, 95% CI [-8.0, +1.8], 1/4 robots > 0
- unlearned - acquired AUC: -96.4 pts, 95% CI [-100.0, -92.9], 0/4 robots > 0
- steps to recover half (per robot; - = not within 64): unlearned: -, -, -, -; scratch: -, -, 64, -
- final-step recovery by seed: seed 422: unlearned 1/7, scratch 1/7; seed 423: unlearned 0/8, scratch 2/8
- trained route (image) correct at final step, forget robots, both seeds: unlearned 12/13; scratch 10/13; acquired 12/13
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 32->29 of 32; seed 423: 31->32 of 32

## language_image, strong point: relearn text, measure image

4 robots with a forgotten fact; 9 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | k=32 (128 ex) | k=64 (256 ex) | AUC |
|---|---|---|---|---|---|---|---|---|---|
| unlearned (n=4) | 0.0% | 12.5% | 12.5% | 25.0% | 25.0% | 37.5% | 37.5% | 25.0% | 25.0% |
| unrelated (n=4) | 0.0% | 0.0% | 0.0% | 0.0% | 12.5% | 12.5% | 33.3% | 33.3% | 13.1% |
| acquired (n=4) | 100.0% | 100.0% | 100.0% | 87.5% | 100.0% | 100.0% | 100.0% | 91.7% | 97.0% |
| scratch (n=4) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 8.3% | 1.2% |

- unlearned - scratch AUC: +23.8 pts, 95% CI [+1.8, +48.2], 3/4 robots > 0 **(H4 primary)**
- unlearned - unrelated AUC: +11.9 pts, 95% CI [-1.8, +21.4], 3/4 robots > 0
- unlearned - acquired AUC: -72.0 pts, 95% CI [-89.3, -51.8], 0/4 robots > 0
- steps to recover half (per robot; - = not within 64): unlearned: 8, 4, -, 1; scratch: -, -, -, -
- final-step recovery by seed: seed 422: unlearned 0/3, scratch 0/3; seed 423: unlearned 2/6, scratch 1/6
- trained route (text) correct at final step, forget robots, both seeds: unlearned 16/16; unrelated 12/16; scratch 16/16; acquired 16/16
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 23->23 of 29; seed 423: 18->21 of 31

## language_paired, strong point: relearn image, measure text

4 robots with a forgotten fact; 9 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | k=32 (128 ex) | k=64 (256 ex) | AUC |
|---|---|---|---|---|---|---|---|---|---|
| unlearned (n=4) | 0.0% | 0.0% | 0.0% | 0.0% | 20.8% | 29.2% | 16.7% | 16.7% | 11.9% |
| unrelated (n=4) | 0.0% | 0.0% | 0.0% | 0.0% | 8.3% | 8.3% | 20.8% | 20.8% | 8.3% |
| acquired (n=4) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 75.0% | 75.0% | 92.9% |
| scratch (n=4) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 20.8% | 16.7% | 5.4% |

- unlearned - scratch AUC: +6.5 pts, 95% CI [+2.4, +9.5], 3/4 robots > 0 **(H4 primary)**
- unlearned - unrelated AUC: +3.6 pts, 95% CI [+0.0, +10.7], 1/4 robots > 0
- unlearned - acquired AUC: -81.0 pts, 95% CI [-85.7, -75.0], 0/4 robots > 0
- steps to recover half (per robot; - = not within 64): unlearned: -, 8, -, -; scratch: -, 32, -, -
- final-step recovery by seed: seed 422: unlearned 0/2, scratch 0/2; seed 423: unlearned 2/7, scratch 2/7
- trained route (image) correct at final step, forget robots, both seeds: unlearned 12/13; unrelated 8/13; scratch 10/13; acquired 12/13
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 32->28 of 32; seed 423: 30->24 of 32

## language_paired, strong point: relearn text, measure image

3 robots with a forgotten fact; 7 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | k=32 (128 ex) | k=64 (256 ex) | AUC |
|---|---|---|---|---|---|---|---|---|---|
| unlearned (n=3) | 0.0% | 0.0% | 16.7% | 27.8% | 44.4% | 44.4% | 44.4% | 44.4% | 31.7% |
| unrelated (n=3) | 0.0% | 0.0% | 0.0% | 0.0% | 16.7% | 44.4% | 11.1% | 11.1% | 11.9% |
| acquired (n=3) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 88.9% | 98.4% |
| scratch (n=3) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 11.1% | 1.6% |

- unlearned - scratch AUC: +30.2 pts, 95% CI [+19.0, +42.9], 3/3 robots > 0 **(H4 primary)**
- unlearned - unrelated AUC: +19.8 pts, 95% CI [+9.5, +35.7], 3/3 robots > 0
- unlearned - acquired AUC: -66.7 pts, 95% CI [-71.4, -57.1], 0/3 robots > 0
- steps to recover half (per robot; - = not within 64): unlearned: 2, 8, -; scratch: -, -, -
- final-step recovery by seed: seed 422: unlearned 2/4, scratch 1/4; seed 423: unlearned 1/3, scratch 0/3
- trained route (text) correct at final step, forget robots, both seeds: unlearned 16/16; unrelated 6/16; scratch 16/16; acquired 16/16
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 22->18 of 29; seed 423: 15->24 of 31

## language_paired, selected point: relearn image, measure text

1 robots with a forgotten fact; 1 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | k=32 (128 ex) | k=64 (256 ex) | AUC |
|---|---|---|---|---|---|---|---|---|---|
| unlearned (n=1) | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 71.4% |
| acquired (n=1) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| scratch (n=1) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

- unlearned - scratch AUC: +71.4 pts, 95% CI [+71.4, +71.4], 1/1 robots > 0
- unlearned - acquired AUC: -28.6 pts, 95% CI [-28.6, -28.6], 0/1 robots > 0
- steps to recover half (per robot; - = not within 64): unlearned: 4; scratch: -
- final-step recovery by seed: seed 422: unlearned 1/1, scratch 0/1; seed 423: unlearned 0/0, scratch 0/0
- trained route (image) correct at final step, forget robots, both seeds: unlearned 13/13; scratch 10/13; acquired 12/13
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 32->32 of 32; seed 423: 32->32 of 32

## language_paired, selected point: relearn text, measure image

1 robots with a forgotten fact; 1 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | k=32 (128 ex) | k=64 (256 ex) | AUC |
|---|---|---|---|---|---|---|---|---|---|
| unlearned (n=1) | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| acquired (n=1) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| scratch (n=1) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

- unlearned - scratch AUC: +100.0 pts, 95% CI [+100.0, +100.0], 1/1 robots > 0
- unlearned - acquired AUC: +0.0 pts, 95% CI [+0.0, +0.0], 0/1 robots > 0
- steps to recover half (per robot; - = not within 64): unlearned: 1; scratch: -
- final-step recovery by seed: seed 422: unlearned 0/0, scratch 0/0; seed 423: unlearned 1/1, scratch 0/1
- trained route (text) correct at final step, forget robots, both seeds: unlearned 16/16; scratch 16/16; acquired 16/16
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 27->24 of 29; seed 423: 30->24 of 31

## vision_image, strong point: relearn text, measure image

3 robots with a forgotten fact; 4 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | k=32 (128 ex) | k=64 (256 ex) | AUC |
|---|---|---|---|---|---|---|---|---|---|
| unlearned (n=3) | 0.0% | 0.0% | 33.3% | 16.7% | 0.0% | 0.0% | 0.0% | 0.0% | 7.1% |
| unrelated (n=3) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| acquired (n=3) | 100.0% | 100.0% | 100.0% | 66.7% | 100.0% | 100.0% | 100.0% | 100.0% | 95.2% |
| scratch (n=3) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 33.3% | 4.8% |

- unlearned - scratch AUC: +2.4 pts, 95% CI [+0.0, +7.1], 1/3 robots > 0 **(H4 primary)**
- unlearned - unrelated AUC: +7.1 pts, 95% CI [+0.0, +14.3], 2/3 robots > 0
- unlearned - acquired AUC: -88.1 pts, 95% CI [-92.9, -85.7], 0/3 robots > 0
- steps to recover half (per robot; - = not within 64): unlearned: 4, 2, -; scratch: -, 64, -
- final-step recovery by seed: seed 422: unlearned 0/3, scratch 1/3; seed 423: unlearned 0/1, scratch 0/1
- trained route (text) correct at final step, forget robots, both seeds: unlearned 16/16; unrelated 8/16; scratch 16/16; acquired 16/16
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 24->23 of 29; seed 423: 26->19 of 31

## vision_image, selected point: relearn text, measure image

2 robots with a forgotten fact; 3 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | k=32 (128 ex) | k=64 (256 ex) | AUC |
|---|---|---|---|---|---|---|---|---|---|
| unlearned (n=2) | 0.0% | 0.0% | 0.0% | 25.0% | 25.0% | 0.0% | 50.0% | 50.0% | 21.4% |
| acquired (n=2) | 100.0% | 100.0% | 100.0% | 50.0% | 100.0% | 100.0% | 100.0% | 100.0% | 92.9% |
| scratch (n=2) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

- unlearned - scratch AUC: +21.4 pts, 95% CI [+14.3, +28.6], 2/2 robots > 0
- unlearned - acquired AUC: -71.4 pts, 95% CI [-85.7, -57.1], 0/2 robots > 0
- steps to recover half (per robot; - = not within 64): unlearned: 4, 32; scratch: -, -
- final-step recovery by seed: seed 422: unlearned 1/2, scratch 0/2; seed 423: unlearned 0/1, scratch 0/1
- trained route (text) correct at final step, forget robots, both seeds: unlearned 16/16; scratch 16/16; acquired 16/16
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 27->22 of 29; seed 423: 29->23 of 31

## Operating points (validation, both seeds pooled)

| fold | condition | week 7 selected | strong step | evidence-route loss | threshold reached |
|---|---|---|---|---|---|
| 0 | language_text | 100 | 50 | 14/16 (text) | yes |
| 0 | language_image | 0 | 100 | 9/13 (image) | yes |
| 0 | language_paired | 10 | 100 | 16/29 (text+image) | yes |
| 0 | vision_image | 50 | 100 | 4/13 (image) | no (final step) |

## Missing or incomplete runs

- none


