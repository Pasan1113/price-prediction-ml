# Phase 03 — Weekly Automatic Model Retraining

Sunday at 22:00 Sri Lanka time / 16:30 UTC. This workflow reads the latest validated CSV already committed by the daily updater. It uses the same concurrency group, agrilanka-ml-write, so two model/data writers do not run concurrently. GitHub schedules are not guaranteed to start exactly on time.

## Design

1. Validate active dataset/model artifacts, then run safety tests.
2. If fewer than 3 new **reported** dates since the active model training date (not carried-forward dates), skip scheduled training without publishing.
3. For each vegetable and 1-/7-calendar-day forecast, evaluate Baseline, Random Forest and Gradient Boosting configurations with four expanding time-series folds. Training labels precede the validation origin; only same-day source report targets qualify.
4. Select configuration by CV MAE only. Reserve the most recent 90 calendar days by forecast origin for a retrospective holdout (at least 30 observed targets per series). Compare the candidate with both persistence baseline and the *existing model configuration refitted on the same pre-holdout data*. Never evaluate a previously full-data-trained incumbent on its own training labels as an unbiased competitor.
5. Each series must be within 5% (or 1 LKR/kg minimum tolerance) of both comparators. The equally weighted mean of candidate MAE divided by max(baseline MAE, 1) must be no greater than the corresponding incumbent score. These are conservative project defaults, not a statistical significance test. A single failing series rejects the entire ten-model bundle. Outcomes from forecast origins after the incumbent's training cutoff are separately logged as a frozen-incumbent monitoring metric when available.
6. Refit the selected configurations on all eligible observed labels in a candidate-only directory, .retraining/. Re-run the full model and HTTP smoke checks there. The active directory is not modified by training.
7. If all gates pass, the job verifies the dataset, active and candidate SHA-256 hashes, copies all ten approved artifacts and the decision report into the isolated CI checkout, then rechecks the final API. Publish the complete bundle in a single normal Git commit. Prior Git commits are the rollback history. No force push.

The evaluation window is retrospective and may overlap data used in previous training experiments; it is not a clean independent prospective test. The final candidate is retrained after evaluation, and the measured performance is not a guarantee for future markets.

## Local check

If you already have the Phase 02 project and its Python 3.12 environment, do the commands in that existing directory. Otherwise create the environment and install requirements.

```powershell
.\.venv312\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv312\Scripts\python.exe -m unittest -v test_weekly_retrain
.\.venv312\Scripts\python.exe weekly_retrain.py --evaluate-only
.\.venv312\Scripts\python.exe scripts/report_retraining.py
```

Expected: 9 unit tests pass. Evaluate-only always runs the full candidate training on sufficient historical data even when no new data arrived. It creates .retraining/decision.json, shows candidate-vs-incumbent-vs-baseline metrics, tests staged candidates, and never approves publishing. It may take a few minutes. Do not commit the .retraining directory.

On this bundled snapshot, the candidate bundle did not meet the gate (Tomato 7-day and Cabbage 7-day failed their per-series guards; aggregate candidate score was worse). Existing models remained unchanged. This is a normal safe outcome, not a workflow fault.

## Update your existing GitHub repository

**Important:** Your GitHub dataset may already be newer after Phase 02. Do NOT replace your current dataset, active models, or .git directory with the older ZIP snapshot. Copy only the new/changed files below into the existing repository; keep the daily workflow.

- .github/workflows/weekly-model-retraining.yml
- .gitignore (merge the new .retraining/ rule if you customized yours)
- weekly_retrain.py
- promote_retrained.py
- test_weekly_retrain.py
- scripts/publish_models.sh
- scripts/report_retraining.py
- README.md
- README_PHASE03.md

```powershell
git pull --ff-only
git add .github/workflows/weekly-model-retraining.yml .gitignore weekly_retrain.py promote_retrained.py test_weekly_retrain.py scripts/publish_models.sh scripts/report_retraining.py README.md README_PHASE03.md
git status
git commit -m "Add weekly quality-gated model retraining"
git push
```

If git pull reports local work or a conflict, resolve it before proceeding. No hard reset or force push is necessary.

## Test in GitHub

Actions → Weekly Model Retraining → Run workflow → default branch. Keep evaluate_only checked for the first test. Inspect the run's job summary, staged checks, and MAE table. A rejected gate is an expected decision and no model commit should appear in evaluate-only mode.

Later, run manually with evaluate_only unchecked to exercise the normal production decision. Possible results:

- skipped_insufficient_new_data: fewer than three new observed dates; no training/push.
- rejected_quality_gate: trained and verified, but quality criteria failed; no push.
- promote: all checks passed. Commit named chore(ml): promote verified weekly model bundle.
- evaluation_only: dry run; no push regardless of gate.
- Failed red workflow: a script, dependency, validation, smoke test, or Git push failed. Investigate logs; no new remote model commit if failure occurred before push.

A successful weekly model commit includes exactly ten serialized files and reports/weekly_retraining.json. Actual deployment is Phase 04. GitHub Actions uses the built-in token with contents: write; branch policies must permit the push. GitHub public standard runners are free, private quota is plan dependent. Training is limited to a 45-minute job and skips when no meaningful new reports are available.

## Local verification records

reports/cloud_phase03_evaluation.json and reports/cloud_phase03_training_log.txt capture the real evaluate-only run on the bundled 2026-12-17 dataset. No active models or datasets were overwritten. These are historical verification evidence, not current deployed model metrics.
