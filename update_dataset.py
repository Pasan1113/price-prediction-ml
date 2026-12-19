"""Append-only daily dataset refresh with fail-safe validation and atomic writes."""
from datetime import datetime
from io import BytesIO
import logging
import os
from pathlib import Path
import shutil
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from forecast_features import VEGETABLES, PRICE_COLUMNS, validate_and_annotate

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
BACKUP_DIR = DATA_DIR / "backups"
LOG_DIR = BASE_DIR / "logs"
CLEANED_FILE = DATA_DIR / "cleaned_prices.csv"
DATASET_URL = "https://huggingface.co/datasets/Rusiru-erandaka/Srilanka-vegetable-prices/resolve/main/price_dataset.csv"
REQUIRED_COLUMNS = ["date", *PRICE_COLUMNS, "is_interpolated", "source_pdf"]
MAX_BYTES = 20 * 1024 * 1024
logger = logging.getLogger(__name__)

def download_dataset():
    """Retry transient network/HTTP failures, but never proceed with bad downloads."""
    logger.info("Downloading online dataset...")
    for attempt in range(1, 4):
        try:
            request = Request(DATASET_URL, headers={"User-Agent":"AgriLanka-DailyDataset/1.0", "Accept":"text/csv"})
            with urlopen(request, timeout=60) as response:
                content = response.read(MAX_BYTES + 1)
            if len(content) > MAX_BYTES:
                raise ValueError("Upstream file exceeds download limit")
            data = pd.read_csv(BytesIO(content))
            logger.info("Downloaded dataset rows: %s", len(data))
            return data
        except (URLError, TimeoutError, OSError) as exc:
            transient = not isinstance(exc, HTTPError) or exc.code in (408, 429, 500, 502, 503, 504)
            if not transient or attempt == 3:
                raise
            logger.warning("Download attempt %d failed; retrying: %s", attempt, exc)
            time.sleep(attempt * 5)

def clean_dataset(df):
    """Normalize columns without silently discarding invalid or duplicate rows."""
    df = df.copy()
    df.columns = df.columns.str.strip()
    if df.columns.duplicated().any():
        raise ValueError("Duplicate columns found")
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df[REQUIRED_COLUMNS].copy()
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    if df.date.isna().any() or not df.date.eq(df.date.dt.normalize()).all():
        raise ValueError("Invalid dates or non-midnight date values")
    if df.date.duplicated().any():
        raise ValueError("Duplicate dates found")
    for col in PRICE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if not np.isfinite(df[col]).all() or not df[col].gt(0).all():
            raise ValueError(f"Invalid price values: {col}")
    flags = df.is_interpolated.astype(str).str.strip().str.lower()
    if not flags.isin(["true","false"]).all():
        raise ValueError("Invalid interpolation metadata")
    df["is_interpolated"] = flags.eq("true")
    if df.source_pdf.isna().any() or df.source_pdf.astype(str).str.strip().eq("").any():
        raise ValueError("Missing source metadata")
    return df.sort_values("date").reset_index(drop=True)

def validate_dataset(df):
    if len(df) < 31:
        raise ValueError("Insufficient historical data")
    # Use the exact same provenance validation as serving/training.
    validated = validate_and_annotate(df)
    today = pd.Timestamp(datetime.now(ZoneInfo("Asia/Colombo")).date())
    if validated.date.max() > today:
        raise ValueError("Future dates found")
    logger.info("Dataset validation successful")

def create_backup():
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup_file = BACKUP_DIR / f"cleaned_prices_{timestamp}.csv"
    shutil.copy2(CLEANED_FILE, backup_file)
    logger.info("Backup created: %s", backup_file.name)
    return backup_file

def update_dataset():
    logger.info("Dataset update started")
    old = clean_dataset(pd.read_csv(CLEANED_FILE))
    validate_dataset(old)
    old_last = old.date.max()
    online = clean_dataset(download_dataset())
    if online.empty:
        raise ValueError("Online dataset is empty")
    validate_dataset(online)
    online_last = online.date.max()
    logger.info("Local dataset last date: %s; upstream last date: %s", old_last.date(), online_last.date())
    if online_last < old_last:
        raise ValueError("Upstream is older than the local dataset; refusing rollback")
    # Revisions should be explicitly reviewed instead of silently rewriting history.
    overlap = old.merge(online, on="date", suffixes=("_old","_online"))
    if len(overlap) != len(old):
        raise ValueError("Upstream no longer covers all historical local dates; review source")
    for col in [*PRICE_COLUMNS, "is_interpolated", "source_pdf"]:
        if not overlap[f"{col}_old"].eq(overlap[f"{col}_online"]).all():
            raise ValueError(f"Upstream changed historical {col}; review revisions before appending")
    new = online.loc[online.date.gt(old_last)]
    if new.empty:
        logger.info("No new data available; existing dataset is unchanged")
        return False
    updated = pd.concat([old,new], ignore_index=True)
    validate_dataset(updated)
    # No modifications to the authoritative file until all validations passed.
    create_backup()
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=CLEANED_FILE.parent,
                                         prefix=".cleaned_prices_", suffix=".tmp", delete=False) as handle:
            tmp_path = Path(handle.name)
            updated.to_csv(handle, index=False, date_format="%Y-%m-%d")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, CLEANED_FILE)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
    logger.info("New records: %s; total records: %s; latest: %s", len(new),len(updated),updated.date.max().date())
    return True

def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.FileHandler(LOG_DIR/"dataset_update.log", encoding="utf-8"),logging.StreamHandler()])
    try:
        updated = update_dataset()
        logger.info("UPDATE STATUS: %s", "SUCCESS" if updated else "NO NEW DATA")
    except Exception:
        logger.exception("UPDATE STATUS: FAILED")
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
