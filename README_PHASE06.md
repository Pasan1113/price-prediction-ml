# AgriLanka — Phase 06: Final End-to-End Testing & Monitoring

This is an additive patch for the existing **ML GitHub repository**, not the Spring Boot or Flutter projects. It adds no runtime packages and does not change datasets, model artifacts, Render configuration, or either writer workflow.

## Schedule (Sri Lanka, UTC+05:30)
- Daily Dataset Update: 20:00 daily (existing).
- Weekly Model Retraining: 22:00 Sunday (existing, promotion quality-gated).
- Cloud ML Health Monitor: 23:45 daily (new, UTC 18:15).
- Render: existing automatic deployment upon published Git commits; check Render settings/events for the actual service.

Scheduled jobs may start late; the monitor is a daily point-in-time check, not continuously running uptime monitoring or a keep-alive service. It uses a separate concurrency group so it does not block the writers. If a deploy is in progress it waits 30 seconds and retries once after a failure; rerun manually after the deployment finishes if necessary.

## Installation (Windows PowerShell)
Run in your current ML repository:
```powershell
git pull --ff-only
```
Resolve any local changes before continuing. Extract the ZIP into that repository root, merging existing .github and scripts folders (do not delete them). No existing dataset or model file is included. Check:
```powershell
py -3.12 -m unittest -v test_cloud_monitor
py -3.12 scripts/monitor_cloud.py
git add .github/workflows/cloud-health-monitor.yml scripts/monitor_cloud.py test_cloud_monitor.py README_PHASE06.md
git status
git commit -m "Add final cloud ML health monitoring"
git push
```
Python standard library only. No virtual environment installation needed. Existing model/runtime environment remains unchanged. If local Python is 3.14, the monitor itself also uses only standard library; the ML training runtime remains 3.12.

## GitHub manual test
1. Actions → Cloud ML Health Monitor → Run workflow → default branch.
2. Open its summary: status, data date, report date, records, model training date, number of models, 25 endpoint checks.
3. PASS means all checks succeeded. PASS_WITH_WARNINGS means checks succeeded with freshness/snapshot warnings. FAIL exits nonzero and the job is red; click job logs.
4. Review GitHub workflow notification settings if you want failure notifications. This patch does not configure new email/SMS channels.
5. Check existing Daily Dataset Update run, then Render deploy events. Where new dataset rows were committed, verify the cloud dataset endpoint matches GitHub. If no new source report arrived, no data commit is expected.
6. Check existing Weekly Model Retraining summary. Evaluate-only, insufficient new data, and quality-gate rejection are all valid non-publishing outcomes. A promotion is the only expected model commit. Rerun this monitor after Render finishes deploying that commit.

## What the monitor checks
- Dataset ready, no reload error, source and latest dates valid, observed plus carried-forward counts consistent.
- The deployed data date is at least the checked-out GitHub CSV's date. For equal dates, row count and all 5 current prices must match.
- When a promoted reports/weekly_retraining.json exists, model cutoff must not precede the promoted cutoff. Checks model coverage (10), common training date, numerical metadata, and HTTP health.
- Predictions: Tomato, Carrot, Beans, Cabbage, Brinjal × 1/7 days = 10.
- History: same five vegetables × 7/30/90 days = 15, with consecutive dates, positive prices, and current price consistent with predictions.
- Warn if latest observed source is more than 3 days old or active model training date is more than 21 days old. These are adjustable monitoring defaults, not automatic retraining or evidence of bad predictions. A missing source report or rejected training candidate may be legitimate.
- Warn (rather than fail) if deployed data is ahead of the checked-out snapshot. Retry when deploy and git snapshot are stable. Does not compare exact model hashes or all historical CSV contents; those are protected by the existing validation/promotion flow.

## Final mobile integration / acceptance
- Stop local FastAPI. Run Spring Boot and Flutter as in Phase 05.
- Log in as farmer. Test each vegetable's 1-/7-day prediction and 7/30/90-day history.
- Verify date and price match public API for the same snapshot. Confirm the app's ongoing authentication and marketplace operations still work.
- Open a request after idle time; it may take longer, or require retry. A free Render service is not guaranteed to be always on.
- Verify invalid horizon/vegetable behavior in the existing API and protected Spring routes; do not post JWT tokens in chat.
- Check a subsequent real daily scheduled run, and a Sunday weekly scheduled run. A green manual test alone does not establish that the schedule has run.
- Keep existing backend and frontend configuration; this monitor targets Render directly, not authenticated Spring Boot. If the app's backend is still local, the mobile app still requires access to that backend.
- If failure: inspect actions log, Render service events/logs and /healthz, /api/dataset/status, /api/models/status. Fix deploy or automation failure before retrying. Do not force push stale datasets or promote rejected candidates.

## Costs and scope
No additional paid service or secret is required. GitHub Actions and Render usage remain subject to your plan's quota and availability. A once-daily HTTP check is not a permanent keep-alive. The monitor confirms API contracts/freshness, not future forecast accuracy; model quality remains governed by Phase 03.
