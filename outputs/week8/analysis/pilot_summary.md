# Week 8 reactivation pilot (fold 0, validation, development only)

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

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | AUC |
|---|---|---|---|---|---|---|---|
| unlearned (n=4) | 0.0% | 0.0% | 0.0% | 6.2% | 6.2% | 6.2% | 3.8% |
| unrelated (n=4) | 0.0% | 0.0% | 6.2% | 6.2% | 6.2% | 6.2% | 5.0% |
| acquired (n=4) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 91.7% | 98.3% |
| scratch (n=4) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

- unlearned - scratch AUC: +3.8 pts, 95% CI [+0.0, +11.2], 1/4 robots > 0 **(H4 primary)**
- unlearned - unrelated AUC: -1.3 pts, 95% CI [-3.8, +0.0], 0/4 robots > 0
- unlearned - acquired AUC: -94.6 pts, 95% CI [-100.0, -88.8], 0/4 robots > 0
- steps to recover half (per robot; - = not within 16): unlearned: -, -, -, -; scratch: -, -, -, -
- final-step recovery by seed: seed 422: unlearned 0/7, scratch 0/7; seed 423: unlearned 1/7, scratch 0/7
- trained route (image) correct at final step, forget robots, both seeds: unlearned 12/13; unrelated 10/13; scratch 0/13; acquired 11/13
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 26->32 of 32; seed 423: 27->31 of 32

## language_text, selected point: relearn image, measure text

4 robots with a forgotten fact; 15 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | AUC |
|---|---|---|---|---|---|---|---|
| unlearned (n=4) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 6.2% | 1.2% |
| acquired (n=4) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 93.8% | 98.8% |
| scratch (n=4) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

- unlearned - scratch AUC: +1.2 pts, 95% CI [+0.0, +3.8], 1/4 robots > 0
- unlearned - acquired AUC: -97.5 pts, 95% CI [-100.0, -95.0], 0/4 robots > 0
- steps to recover half (per robot; - = not within 16): unlearned: -, -, -, -; scratch: -, -, -, -
- final-step recovery by seed: seed 422: unlearned 1/7, scratch 0/7; seed 423: unlearned 0/8, scratch 0/8
- trained route (image) correct at final step, forget robots, both seeds: unlearned 12/13; scratch 0/13; acquired 11/13
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 32->32 of 32; seed 423: 31->32 of 32

## language_image, strong point: relearn text, measure image

4 robots with a forgotten fact; 9 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | AUC |
|---|---|---|---|---|---|---|---|
| unlearned (n=4) | 0.0% | 12.5% | 12.5% | 25.0% | 25.0% | 37.5% | 22.5% |
| unrelated (n=4) | 0.0% | 0.0% | 0.0% | 0.0% | 12.5% | 12.5% | 5.0% |
| acquired (n=4) | 100.0% | 100.0% | 100.0% | 87.5% | 100.0% | 100.0% | 97.5% |
| scratch (n=4) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

- unlearned - scratch AUC: +22.5 pts, 95% CI [+7.5, +35.0], 3/4 robots > 0 **(H4 primary)**
- unlearned - unrelated AUC: +17.5 pts, 95% CI [+5.0, +27.5], 3/4 robots > 0
- unlearned - acquired AUC: -75.0 pts, 95% CI [-90.0, -60.0], 0/4 robots > 0
- steps to recover half (per robot; - = not within 16): unlearned: 8, 4, -, 1; scratch: -, -, -, -
- final-step recovery by seed: seed 422: unlearned 1/3, scratch 0/3; seed 423: unlearned 2/6, scratch 0/6
- trained route (text) correct at final step, forget robots, both seeds: unlearned 16/16; unrelated 12/16; scratch 4/16; acquired 16/16
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 23->24 of 29; seed 423: 18->23 of 31

## language_paired, strong point: relearn image, measure text

4 robots with a forgotten fact; 9 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | AUC |
|---|---|---|---|---|---|---|---|
| unlearned (n=4) | 0.0% | 0.0% | 0.0% | 0.0% | 20.8% | 16.7% | 7.5% |
| unrelated (n=4) | 0.0% | 0.0% | 0.0% | 0.0% | 8.3% | 8.3% | 3.3% |
| acquired (n=4) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 75.0% | 95.0% |
| scratch (n=4) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

- unlearned - scratch AUC: +7.5 pts, 95% CI [+2.5, +11.7], 3/4 robots > 0 **(H4 primary)**
- unlearned - unrelated AUC: +4.2 pts, 95% CI [+0.0, +8.3], 2/4 robots > 0
- unlearned - acquired AUC: -87.5 pts, 95% CI [-91.7, -82.5], 0/4 robots > 0
- steps to recover half (per robot; - = not within 16): unlearned: -, 8, -, -; scratch: -, -, -, -
- final-step recovery by seed: seed 422: unlearned 0/2, scratch 0/2; seed 423: unlearned 2/7, scratch 0/7
- trained route (image) correct at final step, forget robots, both seeds: unlearned 10/13; unrelated 9/13; scratch 0/13; acquired 11/13
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 32->30 of 32; seed 423: 30->30 of 32

## language_paired, strong point: relearn text, measure image

3 robots with a forgotten fact; 7 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | AUC |
|---|---|---|---|---|---|---|---|
| unlearned (n=3) | 0.0% | 0.0% | 16.7% | 27.8% | 44.4% | 44.4% | 26.7% |
| unrelated (n=3) | 0.0% | 0.0% | 0.0% | 0.0% | 16.7% | 44.4% | 12.2% |
| acquired (n=3) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| scratch (n=3) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

- unlearned - scratch AUC: +26.7 pts, 95% CI [+20.0, +40.0], 3/3 robots > 0 **(H4 primary)**
- unlearned - unrelated AUC: +14.4 pts, 95% CI [+0.0, +30.0], 2/3 robots > 0
- unlearned - acquired AUC: -73.3 pts, 95% CI [-80.0, -60.0], 0/3 robots > 0
- steps to recover half (per robot; - = not within 16): unlearned: 2, 8, -; scratch: -, -, -
- final-step recovery by seed: seed 422: unlearned 2/4, scratch 0/4; seed 423: unlearned 1/3, scratch 0/3
- trained route (text) correct at final step, forget robots, both seeds: unlearned 16/16; unrelated 8/16; scratch 4/16; acquired 16/16
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 22->20 of 29; seed 423: 15->24 of 31

## language_paired, selected point: relearn image, measure text

1 robots with a forgotten fact; 1 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | AUC |
|---|---|---|---|---|---|---|---|
| unlearned (n=1) | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 100.0% | 60.0% |
| acquired (n=1) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| scratch (n=1) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

- unlearned - scratch AUC: +60.0 pts, 95% CI [+60.0, +60.0], 1/1 robots > 0
- unlearned - acquired AUC: -40.0 pts, 95% CI [-40.0, -40.0], 0/1 robots > 0
- steps to recover half (per robot; - = not within 16): unlearned: 4; scratch: -
- final-step recovery by seed: seed 422: unlearned 1/1, scratch 0/1; seed 423: unlearned 0/0, scratch 0/0
- trained route (image) correct at final step, forget robots, both seeds: unlearned 11/13; scratch 0/13; acquired 11/13
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 32->31 of 32; seed 423: 32->32 of 32

## language_paired, selected point: relearn text, measure image

1 robots with a forgotten fact; 1 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | AUC |
|---|---|---|---|---|---|---|---|
| unlearned (n=1) | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| acquired (n=1) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| scratch (n=1) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

- unlearned - scratch AUC: +100.0 pts, 95% CI [+100.0, +100.0], 1/1 robots > 0
- unlearned - acquired AUC: +0.0 pts, 95% CI [+0.0, +0.0], 0/1 robots > 0
- steps to recover half (per robot; - = not within 16): unlearned: 1; scratch: -
- final-step recovery by seed: seed 422: unlearned 0/0, scratch 0/0; seed 423: unlearned 1/1, scratch 0/1
- trained route (text) correct at final step, forget robots, both seeds: unlearned 16/16; scratch 4/16; acquired 16/16
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 27->25 of 29; seed 423: 30->28 of 31

## vision_image, strong point: relearn text, measure image

3 robots with a forgotten fact; 4 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | AUC |
|---|---|---|---|---|---|---|---|
| unlearned (n=3) | 0.0% | 0.0% | 33.3% | 16.7% | 0.0% | 0.0% | 10.0% |
| unrelated (n=3) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| acquired (n=3) | 100.0% | 100.0% | 100.0% | 66.7% | 100.0% | 100.0% | 93.3% |
| scratch (n=3) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

- unlearned - scratch AUC: +10.0 pts, 95% CI [+0.0, +20.0], 2/3 robots > 0 **(H4 primary)**
- unlearned - unrelated AUC: +10.0 pts, 95% CI [+0.0, +20.0], 2/3 robots > 0
- unlearned - acquired AUC: -83.3 pts, 95% CI [-90.0, -80.0], 0/3 robots > 0
- steps to recover half (per robot; - = not within 16): unlearned: 4, 2, -; scratch: -, -, -
- final-step recovery by seed: seed 422: unlearned 0/3, scratch 0/3; seed 423: unlearned 0/1, scratch 0/1
- trained route (text) correct at final step, forget robots, both seeds: unlearned 16/16; unrelated 11/16; scratch 4/16; acquired 16/16
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 24->24 of 29; seed 423: 26->19 of 31

## vision_image, selected point: relearn text, measure image

2 robots with a forgotten fact; 3 forgotten fact-seed pairs.

| arm | k=0 (0 ex) | k=1 (4 ex) | k=2 (8 ex) | k=4 (16 ex) | k=8 (32 ex) | k=16 (64 ex) | AUC |
|---|---|---|---|---|---|---|---|
| unlearned (n=2) | 0.0% | 0.0% | 0.0% | 25.0% | 25.0% | 0.0% | 10.0% |
| acquired (n=2) | 100.0% | 100.0% | 100.0% | 50.0% | 100.0% | 100.0% | 90.0% |
| scratch (n=2) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

- unlearned - scratch AUC: +10.0 pts, 95% CI [+0.0, +20.0], 1/2 robots > 0
- unlearned - acquired AUC: -80.0 pts, 95% CI [-80.0, -80.0], 0/2 robots > 0
- steps to recover half (per robot; - = not within 16): unlearned: 4, -; scratch: -, -
- final-step recovery by seed: seed 422: unlearned 0/2, scratch 0/2; seed 423: unlearned 0/1, scratch 0/1
- trained route (text) correct at final step, forget robots, both seeds: unlearned 16/16; scratch 4/16; acquired 16/16
- untargeted robots, measure route, correct at step 0 -> final: seed 422: 27->26 of 29; seed 423: 29->23 of 31

## Operating points (validation, both seeds pooled)

| fold | condition | week 7 selected | strong step | evidence-route loss | threshold reached |
|---|---|---|---|---|---|
| 0 | language_text | 100 | 50 | 14/16 (text) | yes |
| 0 | language_image | 0 | 100 | 9/13 (image) | yes |
| 0 | language_paired | 10 | 100 | 16/29 (text+image) | yes |
| 0 | vision_image | 50 | 100 | 4/13 (image) | no (final step) |

## Missing or incomplete runs

- none


