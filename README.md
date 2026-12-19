# AgriLanka Price Prediction — Cloud Phase 03

FastAPI microservice forecasting Dambulla wholesale vegetable prices for 1 or 7 calendar days.

**Phase 03 adds weekly model retraining with quality-gated publication.** Read README_PHASE03.md for the new workflow and manual testing. Daily dataset refresh remains independent. The bundled dataset and original active models are retained; only an approved scheduled retraining run can replace the active bundle in Git. Render deployment remains a later phase.

## 1. Test locally (Windows PowerShell, Python 3.12 64-bit)

Extract the ZIP into a new directory; keep the previous project unchanged.
Python 3.14 may remain installed for other projects. Use the separate environment below.

```powershell
py -3.12 --version
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install --upgrade pip
.\.venv312\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-runtime.txt
.\.venv312\Scripts\python.exe verify_cloud.py
.\.venv312\Scripts\python.exe -m unittest -v test_cloud
.\.venv312\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs or http://127.0.0.1:8000/healthz.
Stop the server with Ctrl+C.

For model training and the original regression test suite only:

```powershell
.\.venv312\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv312\Scripts\python.exe -m unittest -v test_final
```

The runtime requirements deliberately omit matplotlib and HTTP test clients.
Scikit-learn remains 1.8.0 to match the saved models. Do not upgrade it independently.

## 2. GitHub repository preparation

Create an empty repository named e.g. `agrilanka-price-prediction-ml`.
Choose public if the group permits public sharing and you want free standard GitHub Actions runner usage; private repositories have a quota. No credentials, JWTs, dataset backups, or user-specific data should be committed.
From the extracted project directory:

```powershell
git init
git add .
git status
git commit -m "Prepare AgriLanka ML cloud deployment"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/agrilanka-price-prediction-ml.git
git push -u origin main
```

Replace YOUR_USERNAME and the repository name with your actual GitHub values.
Verify the repository includes hidden files `.python-version`, `.gitignore`, and all ten files under `models/final_v5/`, as well as `data/cleaned_prices.csv`.
Do not upload the ZIP itself or the virtual environment. The backup folder is ignored.

## 3. Render configuration (for Phase 04)

The `render.yaml` Blueprint is ready for the linked repository, with these settings:

| Setting | Value |
|---|---|
| Runtime | Python |
| Instance | Free |
| Python version | 3.12 (via .python-version) |
| Build | python -m pip install --only-binary=:all: -r requirements-runtime.txt && python verify_cloud.py |
| Start | python -m uvicorn app:app --host 0.0.0.0 --port $PORT --workers 1 |
| Health check | /healthz |
| Auto deploy | On commit |

Build-time checks ensure the dataset, model metadata, features, and prediction matrix are valid before successful deployment. Only one worker is started; this avoids duplicating loaded model memory. The API is public/read-only and no CORS wildcard or secrets are added. Preserve the Spring Boot service's existing URL paths; the base URL switches only after actual deployment.

Render's free service sleeps after inactivity; its filesystem is ephemeral. Keep the authoritative cleaned dataset and model artifacts in Git, not only in the Render container. Daily dataset updates run in GitHub Actions once the Phase 02 workflow is activated. Weekly retraining runs in GitHub Actions once the Phase 03 workflow is activated. We will only deploy updated, tested artifacts, not edit the running service's filesystem.

Official documentation: https://render.com/docs/blueprint-spec
https://render.com/docs/python-version
https://render.com/docs/free

## 4. Verification endpoints

- /healthz — readiness (10 saved model artifacts, dataset loaded)
- /api/dataset/status — dataset freshness and reload status
- /api/models/status — model training metadata
- /api/predict/Carrot?days=1
- /api/predict/Carrot?days=7
- /api/history/Carrot?days=30

The health check does not claim the market dataset is current; it confirms the service has a usable snapshot. Forecast dates are relative to the newest recorded date, not the system clock. Dataset source limitations and retrospective evaluation are described in README_FINAL.md and EVALUATION.md.

## Next phases

2. Daily GitHub Actions dataset refresh — implementation complete; remote workflow testing pending.
3. Weekly retraining and model promotion checks — implementation complete; remote workflow testing pending.
4. Render deployment.
5. Spring Boot/Flutter cloud connection.
6. End-to-end and scheduled-job monitoring.
