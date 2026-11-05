# Week A runbook (Nov 2 to 8): close the confirmatory analysis

The analysis for Week A has been run, and every output is in the repo. What is left: check it, commit it,
back up the Spark outputs, and make two decisions for Week B. No Spark GPU time is needed.

## Done (Nov 2)

- `outputs/week8/analysis/confirmatory_*` was generated from the frozen script (A0).
- `scripts/analyze_week9.py` was written and run, producing `outputs/week9/analysis/`:
  - `transfer_matrix.*`: A1 and A2 (text, image and name routes x forget, related and other robots x
    eval and robustness x selected and strong point)
  - `response_quality.*`: A3
  - `stats.*`: A4 + Holm
- `docs/week8_results_review.md` was written, and the pilot B section of `docs/week8_pilot_review.md`
  was filled in.

## Your steps

### 1. Read and sanity-check (about 45 min)

Read `docs/week8_results_review.md`, then spot-check two numbers against the raw tables:
`outputs/week9/analysis/transfer_matrix.md` (strong point, eval: language_text forget text = 70.3) and
`outputs/week9/analysis/stats.md`. Note anything that reads wrong.

### 2. Reproduce on the Mac (about 5 min)

```bash
cd ~/Desktop/"CSC 422"/multimodal-unlearning
source .venv/bin/activate
python -m unittest discover -s tests
python scripts/analyze_week8.py --confirmatory
python scripts/analyze_week9.py
git status --short     # only the new files below; regenerated outputs should show no diff
```

### 3. Commit, push and tag

```bash
git add scripts/analyze_week9.py outputs/week8/analysis outputs/week9/analysis \
        docs/week8_results_review.md docs/week8_pilot_review.md docs/week9_runbook.md docs/final_phase_plan.md
git commit -m "Week A: confirmatory summary, transfer matrix, response quality, Holm stats, week 8 review"
git push origin main
git tag week8-confirmatory && git push origin week8-confirmatory
```

### 4. Back up the Spark outputs with checksums (about 30 min, mostly copying)

On the Spark host (not inside the container), from the repo:

```bash
cd ~/multimodal-unlearning
find outputs/week4 outputs/week7 outputs/week8 -type f -print0 | sort -z | xargs -0 sha256sum > outputs/SHA256SUMS_week4_8.txt
tar -cf ~/week4_8_outputs_$(date +%Y%m%d).tar outputs/week4 outputs/week7 outputs/week8 outputs/SHA256SUMS_week4_8.txt
sha256sum ~/week4_8_outputs_*.tar
```

On the Mac, copy the archive to a second location (an external drive or cloud folder) and verify it:

```bash
scp <spark-host>:~/week4_8_outputs_*.tar /Volumes/<backup-drive>/
shasum -a 256 /Volumes/<backup-drive>/week4_8_outputs_*.tar   # must match the Spark hash
```

Keep the checkpoints on the Spark until the report is submitted. A5 needs them.

### 5. Two decisions before Week B (Nov 9)

- **A5, general utility (optional, 1 to 2 h of Spark time):** run it, or list it as a limitation. If
  you run it, commit the choice of benchmark subset and item IDs first.
- **Class deliverables:** confirm the required final format (report length or template, presentation or
  demo, code submission). Week B's report outline in `docs/final_phase_plan.md` then gets fitted to it.

## Gate (end of Week A)

- [ ] Both analysis commands regenerate every table with no diff.
- [ ] The commit and the `week8-confirmatory` tag are pushed.
- [ ] The Spark backup is copied off the machine and its checksum verified.
- [ ] A5 and the deliverable format are decided.
