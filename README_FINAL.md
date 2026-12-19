# AgriLanka Price Prediction ML — v5

## Quick start (Windows PowerShell)

Extract this ZIP into a new folder, keeping the original project as a backup.
Use Python 3.12 and the matching scikit-learn version because serialized model
artifacts are not safely portable across scikit-learn versions.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v test_final
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs. The saved models are ready; training is not
required before the first launch.

- GET /api/predict/Carrot?days=1
- GET /api/predict/Carrot?days=7
- GET /api/history/Carrot?days=30
- GET /api/dataset/status
- GET /api/models/status

The existing Spring Boot and Flutter request paths, prediction and history
response fields, supported horizons and Dambulla wholesale market are retained.
The FastAPI service has been exercised in-process with HTTP requests. A full
Spring Boot/Flutter end-to-end run on your PC is still required.

## Data refresh and retraining

Stop the API before retraining. Run:

```powershell
.\.venv\Scripts\python.exe update_dataset.py
.\.venv\Scripts\python.exe train_final.py
.\.venv\Scripts\python.exe -m unittest -v test_final
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

The existing upstream Hugging Face dataset is downloaded and cleaned. Updating
cleaned_prices.csv appends newer dates, rejects gaps and invalid values, validates
source provenance, creates a backup and replaces the file atomically. It does
not revise older dates. Dataset reload is automatic in the running API;
model files are loaded at startup and must be reloaded by restarting the API.
The raw CSV in this package is the downloaded 17 December snapshot; future
updates refresh the cleaned CSV, which is the actual training/serving input.

## Dataset provenance

Source URL: https://huggingface.co/datasets/Rusiru-erandaka/Srilanka-vegetable-prices/resolve/main/price_dataset.csv

- Original: 1,419 consecutive daily rows, 2023-01-05 to 2026-11-23.
- Refreshed: 1,443 rows, 2023-01-05 to 2026-12-17, 24 new calendar dates.
- 805 same-date non-interpolated source reports; 638 rows contain values
  carried forward from an earlier dated report, including 32 flagged
  interpolated rows. All 638 carried-forward rows match their referenced
  earlier report's prices for the five vegetables.
- No duplicate dates, date gaps, nonpositive or missing target prices.
- Source-date provenance is inferred from source PDF filenames and checked
  against their corresponding dataset rows; source PDFs were not independently
  verified. Reports may be unavailable on some calendar days.

## Final methodology

Separate direct-horizon price-delta models for 1 and 7 calendar days, for Tomato,
Carrot, Beans, Cabbage and Brinjal. Causal features include current price,
historical lags, rolling statistics, changes, weekday, month, age of source report
and recent observation count. Training and prediction share exactly one feature
function. Historical filled values are retained as inputs, but only same-date
report prices qualify as supervised labels and evaluation targets.

Candidate models: persistence baseline (last known price), random forest and
gradient boosting, three hyperparameter configurations per ML family.
Four expanding chronological folds select the minimum mean absolute error.
Training labels must predate the first validation origin; no future prices
enter the features. Baseline wins exact ties. The retrospective holdout begins
at forecast origin 2026-02-13 and ends with targets through 2026-11-23.
Because prior experiments used these historical data, this is not a previously
unseen independent test. The newly downloaded observations are evaluated with
fixed hyperparameters and a model fitted only through 2026-11-23, from origins
on/after 2026-11-23. This short check contains 17 reported targets per vegetable
for the 1-day horizon and 14 for the 7-day horizon. Subsequent final production
artifacts are refitted using all available eligible labels through 2026-12-17.
The report metrics thus refer to evaluation-stage models, not the all-data
production models.

The new models were chosen ONLY with CV, not by retrospectively selecting models
based on test performance. This means some models underperform baseline in
the new period. New data is a small sample, and prediction errors can be large;
forecasts are estimates, not guaranteed future prices. Older saved MAEs include
filled targets, so do not directly compare them with these new MAEs.
For continued monitoring, record predictions prospectively against newly posted
reports and retain the baseline as a benchmark.

## Reports

- reports/dataset_audit.json — source provenance and dataset fingerprint
- reports/final_metrics.csv — CV, retrospective and new-period MAE, RMSE,
  MAPE in percent, baseline MAE, and count
- reports/cv_candidates.csv — all 70 candidate configuration CV results
- reports/predictions.csv — actual, predicted and baseline paired prices
- reports/actual_vs_predicted_1day.png and actual_vs_predicted_7day.png
- reports/verification.txt — local automated test result

Price errors are LKR/kg except MAPE (%). CV uses absolute price error.
See EVALUATION.md for a concise summary. No artificial accuracy percentage
is reported. The project uses a small search grid rather than the older
exhaustive tuning, for repeatable runs.

## Compatibility

This is a standalone final ML package; original experimental models/scripts
remain in your original ZIP. Do not overwrite the final models with legacy
pickle files. Only load model files from a trusted source. Pin dependencies and
rebuild the models for any scikit-learn upgrade. The API does not automatically
retrain on a data refresh. Deployment and scheduling remain environment-specific
tasks.
