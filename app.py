from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from threading import RLock
from datetime import datetime, timezone
import logging
import sklearn
from forecast_features import validate_and_annotate, make_features


# ==========================================
# 1. FastAPI Configuration
# ==========================================

app = FastAPI(
    title="AgriLanka Price Prediction API",
    version="5.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173"
    ],
    allow_credentials=True,
    allow_methods=["GET"],
    allow_headers=["*"]
)

BASE_DIR = Path(__file__).resolve().parent

vegetables = [
    "Tomato",
    "Carrot",
    "Beans",
    "Cabbage",
    "Brinjal"
]


# ==========================================
# 2. Load Historical Dataset
# ==========================================

DATASET_PATH = BASE_DIR / "data" / "cleaned_prices.csv"
logger = logging.getLogger("uvicorn.error")
dataset_lock = RLock()


def file_signature():
    stat = DATASET_PATH.stat()
    return (stat.st_mtime_ns, stat.st_size, stat.st_ino)


def load_dataset():
    before = file_signature()
    data = pd.read_csv(DATASET_PATH)
    data["date"] = pd.to_datetime(data["date"], errors="raise")
    data = data.sort_values("date").reset_index(drop=True)
    if len(data) < 31 or data["date"].isna().any():
        raise ValueError("Insufficient data or invalid dates")
    if data["date"].duplicated().any():
        raise ValueError("Duplicate dates found")
    if not data["date"].eq(data["date"].dt.normalize()).all():
        raise ValueError("Dates must be daily dates")
    if not data["date"].diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("Dataset contains missing dates")
    for vegetable in vegetables:
        column = f"wholesale_dambulla_{vegetable}"
        data[column] = pd.to_numeric(data[column], errors="raise")
        if not np.isfinite(data[column]).all() or (data[column] <= 0).any():
            raise ValueError(f"Invalid prices for {vegetable}")
    after = file_signature()
    if before != after:
        raise ValueError("Dataset changed during reading; retry required")
    return validate_and_annotate(data), after


# Initial load must succeed before the API starts.
df, loaded_signature = load_dataset()
last_loaded_at = datetime.now(timezone.utc).isoformat()
reload_error = None
failed_signature = None


def get_dataset():
    global df, loaded_signature, last_loaded_at, reload_error, failed_signature
    with dataset_lock:
        signature = None
        try:
            signature = file_signature()
            if signature == loaded_signature:
                reload_error = None
                failed_signature = None
            elif signature != failed_signature:
                candidate, candidate_signature = load_dataset()
                if candidate["date"].iloc[-1] < df["date"].iloc[-1]:
                    raise ValueError("Dataset latest date moved backwards")
                df = candidate
                loaded_signature = candidate_signature
                last_loaded_at = datetime.now(timezone.utc).isoformat()
                reload_error = None
                failed_signature = None
                logger.info("Dataset reloaded: %s rows, latest %s", len(df), df["date"].iloc[-1])
        except Exception as exc:
            if reload_error != str(exc):
                logger.warning("Dataset reload failed; retaining last valid data: %s", exc)
            reload_error = str(exc)
            # Retry transient read errors on subsequent requests.
            failed_signature = signature if isinstance(exc, ValueError) and "changed during reading" not in str(exc) else None
        return df


@app.get("/api/dataset/status")
def dataset_status():
    with dataset_lock:
        data = get_dataset()
        return {
            "status": "using_last_valid_dataset" if reload_error else "ready",
            "total_records": len(data),
            "latest_date": data["date"].iloc[-1].strftime("%Y-%m-%d"),
            "last_loaded_at": last_loaded_at,
            "reload_error": reload_error,
            "latest_source_date": data["source_date"].iloc[-1].strftime("%Y-%m-%d"),
            "observed_records": int(data["observed"].sum()),
            "carried_forward_records": int((~data["observed"]).sum()),
        }


print("Historical dataset loaded successfully")
print("Total rows:", len(df))
print("Latest date:", df["date"].iloc[-1])


# ==========================================
# 3. Load Prediction Models
# ==========================================

models = {}
for vegetable in vegetables:
    models[vegetable] = {}
    for days in (1, 7):
        path = BASE_DIR / "models" / "final_v5" / f"{vegetable.lower()}_{days}day.pkl"
        saved = joblib.load(path)
        if saved["sklearn_version"] != sklearn.__version__:
            raise RuntimeError("Model and scikit-learn versions differ; install requirements.txt or retrain")
        if saved["vegetable"] != vegetable or saved["forecast_days"] != days:
            raise RuntimeError("Model artifact metadata mismatch")
        models[vegetable][days] = saved

def build_features(vegetable, df, days):
    latest_date = df["date"].iloc[-1]
    current_price = float(df[f"wholesale_dambulla_{vegetable}"].iloc[-1])
    features = make_features(df, vegetable, days).iloc[-1].to_dict()
    return features, current_price, latest_date, latest_date + pd.Timedelta(days=days)

def build_1day_features(vegetable, df):
    return build_features(vegetable, df, 1)

def build_7day_features(vegetable, df):
    return build_features(vegetable, df, 7)

@app.get("/api/models/status")
def model_status():
    return {
        "models": [
            {"vegetable": v, "forecast_days": h, "selected_method": m["selected_method"],
             "trained_through": m["trained_through"], "cv_mae": round(m["cv_mae"], 2)}
            for v, horizons in models.items() for h, m in horizons.items()
        ],
        "evaluation_target": "Same-date source report only",
        "dataset_latest_date": get_dataset()["date"].iloc[-1].strftime("%Y-%m-%d")
    }

# ==========================================
# 6. Home Endpoint
# ==========================================

@app.get("/healthz")
def health():
    """Readiness check; startup already validates the dataset and artifacts.

    Use the last successfully loaded snapshot, so a transient reload failure
    is visible via /api/dataset/status without taking down the working API.
    """
    with dataset_lock:
        return {
            "status": "ok",
            "models_loaded": sum(len(horizons) for horizons in models.values()),
            "dataset_latest_date": df["date"].iloc[-1].strftime("%Y-%m-%d"),
        }


@app.get("/")
def home():

    return {
        "message": "AgriLanka ML API is running",
        "supported_forecast_days": [1, 7],
        "supported_vegetables": vegetables
    }


# ==========================================
# 7. Price Prediction Endpoint
# ==========================================

@app.get("/api/predict/{vegetable}")
def predict_price(
    vegetable: str,
    days: int = 7
):

    vegetable = vegetable.strip().capitalize()

    # Validate vegetable

    if vegetable not in vegetables:

        raise HTTPException(
            status_code=404,
            detail="Vegetable not supported"
        )

    # Validate forecast period

    if days not in [1, 7]:

        raise HTTPException(
            status_code=400,
            detail="Forecast days must be 1 or 7"
        )

    df = get_dataset()
    saved = models[vegetable][days]

    # Build features

    if days == 1:

        (
            feature_values,
            current_price,
            latest_date,
            prediction_date

        ) = build_1day_features(vegetable, df)

    else:

        (
            feature_values,
            current_price,
            latest_date,
            prediction_date

        ) = build_7day_features(vegetable, df)

    method = saved["selected_method"]

    # Identify prediction type

    prediction_type = saved.get(
        "prediction_type",
        "direct"
    )

    # Machine Learning Prediction

    if method in [
        "Random Forest",
        "Gradient Boosting"
    ]:

        required_features = saved["features"]

        missing_features = [
            feature
            for feature in required_features
            if feature not in feature_values
        ]

        if missing_features:

            raise HTTPException(
                status_code=500,
                detail="Missing model features: "
                + ", ".join(missing_features)
            )

        X = pd.DataFrame(
            [feature_values]
        )[required_features]

        if not np.isfinite(
            X.to_numpy(dtype=float)
        ).all():

            raise HTTPException(
                status_code=503,
                detail="Invalid prediction features"
            )

        model_output = float(
            saved["model"].predict(X)[0]
        )

        # Delta prediction

        if prediction_type == "delta":

            predicted_price = (
                current_price + model_output
            )

        # Direct price prediction

        elif prediction_type == "direct":

            predicted_price = model_output

        else:

            raise HTTPException(
                status_code=500,
                detail="Unsupported prediction type"
            )

    # Persistence Baseline

    elif method == "Baseline":

        predicted_price = current_price

    else:

        raise HTTPException(
            status_code=500,
            detail="Unsupported prediction method"
        )

    if not np.isfinite(predicted_price):

        raise HTTPException(
            status_code=500,
            detail="Invalid model prediction"
        )

    # Prevent negative prices

    predicted_price = max(
        0.0,
        predicted_price
    )

    # Existing API response structure

    return {

        "vegetable": vegetable,

        "market": "Dambulla",

        "price_type": "Wholesale",

        "currency": "LKR",

        "unit": "kg",

        "last_recorded_date":
            latest_date.strftime("%Y-%m-%d"),

        "prediction_date":
            prediction_date.strftime("%Y-%m-%d"),

        "current_price":
            round(current_price, 2),

        "predicted_price":
            round(predicted_price, 2),

        "forecast_days": days,

        "prediction_method": method
    }

# ==========================================
# 8. Historical Price Endpoint
# ==========================================

@app.get("/api/history/{vegetable}")
def get_price_history(
    vegetable: str,
    days: int = 30
):

    vegetable = vegetable.strip().capitalize()

    # Validate vegetable

    if vegetable not in vegetables:

        raise HTTPException(
            status_code=404,
            detail="Vegetable not supported"
        )

    # Validate history period

    if days not in [7, 30, 90]:

        raise HTTPException(
            status_code=400,
            detail="History days must be 7, 30 or 90"
        )

    price_col = f"wholesale_dambulla_{vegetable}"

    df = get_dataset()

    # Select historical prices

    history = df[
        ["date", price_col]
    ].tail(days).copy()

    prices = []

    for _, row in history.iterrows():

        prices.append({
            "date": row["date"].strftime("%Y-%m-%d"),
            "price": round(float(row[price_col]), 2)
        })

    # Calculate price statistics

    average_price = float(
        history[price_col].mean()
    )

    minimum_price = float(
        history[price_col].min()
    )

    maximum_price = float(
        history[price_col].max()
    )

    first_price = float(
        history[price_col].iloc[0]
    )

    latest_price = float(
        history[price_col].iloc[-1]
    )

    price_change = latest_price - first_price

    price_change_percentage = (
        (price_change / first_price) * 100
        if first_price > 0
        else None
    )

    return {

        "vegetable": vegetable,

        "market": "Dambulla",

        "price_type": "Wholesale",

        "currency": "LKR",

        "unit": "kg",

        "history_days": days,

        "total_records": len(prices),

        "start_date":
            history["date"].iloc[0].strftime("%Y-%m-%d"),

        "end_date":
            history["date"].iloc[-1].strftime("%Y-%m-%d"),

        "current_price":
            round(latest_price, 2),

        "average_price":
            round(average_price, 2),

        "minimum_price":
            round(minimum_price, 2),

        "maximum_price":
            round(maximum_price, 2),

        "price_change":
            round(price_change, 2),

        "price_change_percentage":
            round(price_change_percentage, 2)
            if price_change_percentage is not None
            else None,

        "prices": prices
    }