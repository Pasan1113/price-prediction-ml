"""Shared causal features and source-date provenance for training and serving."""
from pathlib import Path
import numpy as np
import pandas as pd

VEGETABLES = ["Tomato", "Carrot", "Beans", "Cabbage", "Brinjal"]
PRICE_COLUMNS = [f"wholesale_dambulla_{v}" for v in VEGETABLES]
DATA_PATH = Path(__file__).resolve().parent / "data" / "cleaned_prices.csv"

def validate_and_annotate(data):
    d = data.copy()
    d["date"] = pd.to_datetime(d["date"], errors="raise")
    d = d.sort_values("date").reset_index(drop=True)
    if len(d) < 31 or d.date.isna().any() or d.date.duplicated().any():
        raise ValueError("Invalid dates or insufficient records")
    if not d.date.eq(d.date.dt.normalize()).all() or not d.date.diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("Expected consecutive midnight calendar dates")
    for col in PRICE_COLUMNS:
        d[col] = pd.to_numeric(d[col], errors="raise")
        if not np.isfinite(d[col]).all() or not d[col].gt(0).all():
            raise ValueError(f"Invalid price column: {col}")
    flags = d.is_interpolated.astype(str).str.strip().str.lower()
    if not flags.isin(["true", "false"]).all():
        raise ValueError("Invalid interpolation flag")
    d["source_date"] = pd.to_datetime(d.source_pdf.astype(str).str.extract(r"price_report_(\d{8})", expand=False), format="%Y%m%d", errors="coerce")
    if d.source_date.isna().any() or d.source_date.gt(d.date).any():
        raise ValueError("Invalid or future source report date")
    d["observed"] = d.source_date.eq(d.date) & flags.eq("false")
    # Filled prices must agree with the original report already present in history.
    previous = d.loc[d.observed].set_index("date")[PRICE_COLUMNS]
    filled = d.loc[~d.observed]
    linked = previous.reindex(filled.source_date).to_numpy()
    if not np.array_equal(filled[PRICE_COLUMNS].to_numpy(), linked):
        raise ValueError("Non-observed values do not match an earlier observed source; review provenance")
    return d

def make_features(d, vegetable, days):
    if days not in (1, 7):
        raise ValueError("Only 1- and 7-calendar-day forecasts are supported")
    price = d[f"wholesale_dambulla_{vegetable}"]
    a = pd.DataFrame({"current_price": price})
    for lag in (1,2,3,7,14,30):
        a[f"lag_{lag}"] = price.shift(lag)
    for w in (7,14,30):
        a[f"mean_{w}"] = price.rolling(w).mean()
        a[f"std_{w}"] = price.rolling(w).std()
    a["min_7"] = price.rolling(7).min()
    a["max_7"] = price.rolling(7).max()
    for lag in (1,7,14,30):
        a[f"change_{lag}"] = price - a[f"lag_{lag}"]
    target_date = d.date + pd.Timedelta(days=days)
    a["target_month"] = target_date.dt.month
    a["target_weekday"] = target_date.dt.dayofweek
    a["source_age_days"] = (d.date - d.source_date).dt.days
    a["observed_count_7"] = d.observed.astype(int).rolling(7).sum()
    return a

def supervised(d, vegetable, days):
    X = make_features(d, vegetable, days)
    columns = list(X.columns)
    rows = X.assign(origin_date=d.date, target_date=d.date + pd.Timedelta(days=days),
                    target_price=d[f"wholesale_dambulla_{vegetable}"].shift(-days),
                    target_observed=d.observed.shift(-days, fill_value=False))
    # Filled input history is causal; filled labels are not actual market observations.
    rows = rows.loc[rows.target_observed].dropna().reset_index(drop=True)
    return rows, columns
