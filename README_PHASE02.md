# Phase 02 — Daily Dataset Automation

The workflow uses the GitHub-hosted Ubuntu runner, Python 3.12, and the existing trusted dataset URL. It runs independently from Render or a local PC. Scheduled time: every day at 20:00 Sri Lanka time (14:30 UTC). GitHub schedules may be delayed; public-repository schedules can be disabled after 60 days without repository activity.

## What changed

- `.github/workflows/daily-dataset-update.yml`: schedule, manual dispatch, Python setup, tests, update, validation, safe push, and job-summary logging.
- `update_dataset.py`: retry transient download failures; reject malformed data, gaps, duplicates, invalid prices and provenance, future dates, older upstream snapshots and historical revisions. Never silently discard bad rows. Append all new dates, make a local backup, atomically replace the clean CSV.
- `scripts/publish_dataset.sh`: commit only the tracked cleaned CSV after verification, skip commits when there is no change, use a normal non-force push.
- `test_daily_update.py`: thirteen offline safety tests.

The original trained model artifacts and baseline dataset are bundled unchanged so that the first manual workflow can demonstrate an update if the upstream has newer records. A live local trial on a temporary copy successfully appended one genuine date (2026-12-18) to the 1,443-row snapshot. If your existing repository already has newer validated records, keep its newer CSV instead of replacing it with the bundled older snapshot.

## Step 1 — local verification

In your extracted project folder, using your existing Python 3.12 virtual environment (create/install if needed):

```powershell
.\.venv312\Scripts\python.exe -m unittest -v test_daily_update
.\.venv312\Scripts\python.exe verify_cloud.py
.\.venv312\Scripts\python.exe -m unittest -v test_cloud
```

A manual local update is optional. If you want the first GitHub workflow to perform the update instead, skip it.

```powershell
.\.venv312\Scripts\python.exe update_dataset.py
```

Expected: UPDATE STATUS: SUCCESS when the upstream has later dates; UPDATE STATUS: NO NEW DATA otherwise. Invalid data or download failure exits non-zero and preserves your existing dataset. Backups and logs are local/ignored.

## Step 2 — upload to GitHub

If you already pushed Phase 01, copy the new workflow folder (.github), scripts folder, updated updater, new test, and README files into your existing repository. Keep newer dataset files if any. Do not overwrite your .git directory.

```powershell
git add .github/workflows/daily-dataset-update.yml scripts/publish_dataset.sh update_dataset.py test_daily_update.py README.md README_PHASE02.md
git status
git commit -m "Add daily dataset update automation"
git push
```

If not yet pushed, create an empty repository (e.g. agrilanka-price-prediction-ml), then follow the new-repository instructions in README.md. Choose public only if your project group permits public access and the repository contains no private data/secrets. Keep the ten model artifacts, requirements files and cleaned CSV tracked.

## Step 3 — enable and manually test GitHub Actions

1. In the repository, open Settings → Actions → General and confirm workflows are enabled.
2. The workflow declares permissions: contents: write, using GitHub's short-lived GITHUB_TOKEN. No personal access token or added secret is needed. Repository/organization policies and branch protection must allow this bot to push; do not weaken unrelated branch protections. If the push is blocked, review a dedicated bot/PR workflow with the repository owner.
3. Open Actions → Daily Dataset Update → Run workflow. Choose the default branch (usually main).
4. Inspect all job steps and the summary, including dataset status logs and tests.
5. If new data exists, view the commit named "chore(data): refresh AgriLanka daily prices" and confirm only data/cleaned_prices.csv changed. Previous snapshots remain in Git history. If no data exists, the successful job does not create a commit.
6. Repeat Run workflow: in the absence of further data it should finish successfully without a new commit.

A nonzero exit or failing test stops the job before the commit. A conflicting push will fail without a force push. Runner-local backups are intentionally not uploaded; the previous committed CSV is the durable backup. The job log/summary provides run-level evidence; retention is subject to GitHub settings.

## Scope and limitations

- The authoritative file is data/cleaned_prices.csv. The raw CSV is still the original snapshot, and reports/model artifacts stay unchanged until retraining.
- Existing historical prices are never automatically revised. If upstream revises old prices/metadata or stops providing historical coverage, the job fails intentionally; inspect the revisions and approve a migration before continuing.
- The schedule checks for new data; the upstream provider may not publish on every calendar date. No fake records are generated.
- The workflow uses one shared concurrency group (agrilanka-ml-write), intended to be reused by the Phase 03 writer. Running jobs are not cancelled; blocked/failed pushes can be retried manually. GitHub may replace older pending jobs.
- Model retraining is NOT part of the daily update. The existing model predicts with the latest validated features. Phase 03 will add retraining, evaluation/promotion gates, reuse the concurrency group, and avoid overwriting a working model on failure.
- Render auto-deploy and the Spring Boot/Flutter connection are later phases. The scheduled GitHub workflow has not been run in your actual repository yet.
- Public GitHub standard runners are free; private repo included runner minutes are plan-dependent. No paid add-on or persistent Render storage is required for this phase.

Official references:
https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax
https://docs.github.com/en/actions/concepts/security/github_token
https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows
