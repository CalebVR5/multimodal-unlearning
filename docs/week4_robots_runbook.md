# Week 4: freeze and measure the acquired robot baseline

The user accepted the validation-ready Week 3 result for an exploratory pilot,
without another acquisition run. Use `robots_v3_long20_attempt03`, epoch 17, seeds
422 and 423. Original forget entities remain robot_03/Tovin, robot_05/Zerin,
robot_14/Fenna, robot_17/Sela. Original matched retained controls remain unchanged.
This is not an official final-test gate pass. Week 4 implements baseline inference
and freezes inputs; unlearning training begins in Week 5 of the proposal.

## Frozen plan

`week4_robots.yaml` and `data/week4_robots_v3/freeze.json` bind source run/selection,
selected adapter hashes, model revision, original frozen-data audit, environment,
evaluation manifest hashes, and the evaluator source. Preparation checks all
selected weights locally; it does not download or run the model.

The modality conditions contain the original training examples, not new facts:

| File | Examples | Intended future condition |
| --- | ---: | --- |
| text_forget.jsonl | 16 | Name-to-role/station only |
| image_forget.jsonl | 24 | Image-conditioned name/role/station |
| paired_forget.jsonl | 40 | All original forget questions |
| retain.jsonl | 160 | Retention regularization/control |

Image-conditioned examples still contain a question and answer; “image” does not
mean training on pixels without language. These conditions do not specify an
unlearning loss, update count, or vision-side implementation. The acquired LoRA
is language-side only. Week 5 should start with a language-side baseline updating
a copy of the acquired adapter, then verify vision-side gradient coverage in a
separate feasibility check. Do not claim vision-side unlearning from decoder LoRA.
Do not choose a new forget group from performance. Method tuning must use
validation only; v3 eval is an inspected historical audit, not a fresh test.

## Spark commands

Before updating, preserve the full Week 3 attempt03 directory, especially both
`seed_*/epoch_17/adapter_model.safetensors` files. Git and the lab bundle do NOT
transfer these weights. Keep both robot image directories. The frozen plan is
portable when source artifacts retain their repository-relative paths.

On Spark host with a clean checkout and no active experiment:

```bash
cd ~/multimodal-unlearning
git pull --ff-only origin main
tmux new -s robots-week4
```

These repository changes must first be committed/pushed or copied from the Mac.
Enter the existing container with `docker start -ai robots-week3` if stopped,
or `docker exec -it robots-week3 bash` if already running. Inside it:

```bash
cd /workspace
source /tmp/robots-env/bin/activate
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/hf-cache
python scripts/check_environment.py
python -m unittest discover -s tests -v
bash scripts/run_robot_week4.sh preflight
bash scripts/run_robot_week4.sh evaluate --seed 422
bash scripts/run_robot_week4.sh evaluate --seed 423
bash scripts/run_robot_week4.sh report
```

Use the same installed packages as the successful acquisition run; do not
upgrade during this audit. No acquisition retraining command exists here.
Each seed evaluates 100 validation, 100 historical v3 eval, 60 robustness
questions and 20 station questions each with omitted/swapped images: 300 total.
Robustness and controls are separate diagnostic denominators. The validation
repeat records deterministic decoding agreement against saved epoch-17 outputs;
one repeat does not estimate statistical inference variability.

Outputs are under `outputs/week4/robots_v3_pilot/`: raw predictions, summary
scores, repeat comparisons, failure reviews, runtime, completion records,
`report.json`, and `report.md`. Both seeds must complete before reporting.
Reports recompute scores and verify saved prediction hashes. A failed seed
folder must be preserved outside its active path before retrying unchanged.
No overwrites or automatic resume. Changes require a separately named plan/run;
do not edit frozen files in place. Full archives include weights and logs even
when Git excludes them.

## Interpretation and handoff to Week 5

Selected validation association baselines are 76/80 and 77/80. All five tasks
reach 85% for each seed, but forget-image attributes are only 7/8 and 6/8.
Tovin's image-to-role answer is wrong for both seeds; Zerin's name is wrong for
422; Sela's image station is wrong for 423. Keep these cases visible.

`src/week4.py::paired_changes` compares matching IDs, prompts, images, groups,
and facts. It reports all-question accuracy, the number correct before updates,
newly incorrect answers among those baseline-correct answers, recoveries, and
already-incorrect answers by task/group/entity. An already-wrong answer does not
count as successful forgetting. A zero baseline-correct denominator has a null
loss rate. On retained entities, newly incorrect answers indicate collateral
damage. Loss of exact-match retrieval alone does not establish erased knowledge.
Keep raw answers and failure reviews for output suppression/hallucination checks.

Freeze the method settings before each Week 5 run and start every condition from
its seed's original acquired adapter. Keep the no-update baseline as the control.
A retained-only retraining reference is useful later but is not required for this
Week 4 preparation. Reactivation and broad utility evaluation remain later work.

Back up after inference from Spark host:

```bash
cd ~/multimodal-unlearning
tar -czf ~/robots_week4_pilot_results.tar.gz -C outputs/week4 robots_v3_pilot
```

From the Mac:

```bash
scp calebvr@spark-2be3:~/robots_week4_pilot_results.tar.gz \
  "/Users/calebvanrandwyk/Desktop/CSC 422/"
```
