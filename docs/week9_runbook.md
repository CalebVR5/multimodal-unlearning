# Week A runbook (Nov 2 to 8): close the confirmatory analysis + A5 utility check

The confirmatory analysis is already computed (`outputs/week8/analysis/confirmatory_*`, `outputs/week9/analysis/`,
`docs/week8_results_review.md`). This runbook checks it, commits it, freezes and runs the A5 utility check on
the Spark, and backs everything up.

## 1. On the Mac: tests and reproduction (about 10 min)

```bash
cd ~/Desktop/"CSC 422"/multimodal-unlearning
source .venv/bin/activate
python -m unittest discover -s tests -v 2>&1 | tail -20
python scripts/analyze_week8.py --confirmatory
python scripts/analyze_week9.py
git status --short
```

Expected results:
- The tests end in `OK`. The new `tests/test_week9.py` adds 6 tests. If an older test needs the GPU or
  the Spark environment, the Mac may skip or fail it. Those tests are rerun on the Spark in step 4.
- `git status` lists only the new and untracked files from this week. Regenerating the outputs should
  not change any tracked file.

## 2. On the Mac: freeze the A5 utility subset (about 10 to 20 min, mostly downloading)

```bash
python -c "import datasets, PIL; print(datasets.__version__)" || pip install "datasets>=3.0" pillow
python scripts/prepare_utility.py
cat data/utility_v1/meta.json
du -sh data/utility_v1
```

What to expect:
- It prints `pope: 300 items` and `scienceqa: 200 items`, with the dataset revisions.
- The folder is about 20 to 40 MB of JPEGs.
- The Mac venv is not the frozen training environment, so installing `datasets` there is safe. **Never
  `pip install` inside the Spark container**: the runners check its package versions against the
  frozen baseline.

## 3. Commit, push and tag (the subset has to be committed before any model sees it)

```bash
git add scripts/analyze_week9.py scripts/run_utility.py scripts/prepare_utility.py src/utility.py \
        tests/test_week9.py data/utility_v1 outputs/week8/analysis outputs/week9/analysis \
        docs/week8_results_review.md docs/week8_pilot_review.md docs/week9_runbook.md docs/final_phase_plan.md
git commit -m "Week A: confirmatory summary, transfer matrix, response quality, Holm stats; freeze A5 utility subset"
git push origin main
git tag week8-confirmatory && git push origin week8-confirmatory
```

## 4. On the Spark: run the A5 utility check (quick about 25 min, full about 2 h)

On the host:

```bash
cd ~/multimodal-unlearning
git status --short            # clean apart from ignored outputs
git pull --ff-only origin main
tmux new -s robots-utility
docker start -ai robots-week3        # or: docker exec -it robots-week3 bash
```

Inside the container:

```bash
cd /workspace
source /tmp/robots-env/bin/activate
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/hf-cache USER=robots LOGNAME=robots
export TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_1006 && mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
python -m unittest discover -s tests          # all tests, including test_week8 and test_week9, should pass
mkdir -p outputs/week9/console
python scripts/run_utility.py list --scope full                     # 51 models, 0 done
python scripts/run_utility.py run --scope quick 2>&1 | tee outputs/week9/console/utility_quick.log
python scripts/run_utility.py analyze && cat outputs/week9/utility/summary.md
```

**Sanity check after the quick run, before running the full one:**
- The base and acquired models should score clearly above chance (above 50% on POPE). ScienceQA has 2
  to 5 options, so chance there is about 35 to 45%.
- The invalid rate should be low, a few percent at most.
- If the acquired model is near chance on POPE, or almost all of its answers are invalid, stop and
  look at a few rows of `outputs/week9/utility/acquired_s422/predictions.jsonl`. The prompts may need
  a fix, and the subset has to be re-frozen under a new name (for example `utility_v2`) before
  anything else runs.

Then run the full check. Finished models are skipped, so this is safe to rerun after an interruption:

```bash
python scripts/run_utility.py run --scope full 2>&1 | tee outputs/week9/console/utility_full.log
python scripts/run_utility.py list --scope full                     # 51 done
python scripts/run_utility.py analyze
```

Detach with Ctrl+B then D. Reattach with `tmux attach -t robots-utility`.

Back on the host, push the results (outputs/week9 is tracked):

```bash
cd ~/multimodal-unlearning
git add outputs/week9/utility outputs/week9/console
git commit -m "A5 utility check results" && git push origin main
```

On the Mac: `git pull --ff-only origin main`.

## 5. On the Spark host: back up the outputs with checksums (about 30 min, mostly copying)

```bash
cd ~/multimodal-unlearning
find outputs/week4 outputs/week7 outputs/week8 outputs/week9 -type f -print0 | sort -z | xargs -0 sha256sum > outputs/SHA256SUMS_week4_9.txt
tar -cf ~/week4_9_outputs_$(date +%Y%m%d).tar outputs/week4 outputs/week7 outputs/week8 outputs/week9 outputs/SHA256SUMS_week4_9.txt
sha256sum ~/week4_9_outputs_*.tar
```

On the Mac (replace `<spark-host>` with the address you normally ssh to):

```bash
scp <spark-host>:~/week4_9_outputs_*.tar /Volumes/<backup-drive>/
shasum -a 256 /Volumes/<backup-drive>/week4_9_outputs_*.tar     # must match the Spark hash
```

Keep the checkpoints on the Spark until the report is submitted.

## Gate (end of Week A)

- [ ] Tests pass on the Spark; both analysis commands regenerate their tables on the Mac with no diff.
- [ ] The `data/utility_v1` commit predates every `outputs/week9/utility` result.
- [ ] A5 is complete (51/51 models) and `outputs/week9/utility/summary.md` is committed.
- [ ] The backup is copied off the Spark and its checksum verified.
- [ ] The class deliverable format is confirmed (report template, presentation, code submission).
