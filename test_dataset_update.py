import pandas as pd
import pytest

import update_dataset as updater


@pytest.fixture
def sample_data():

    dates = pd.date_range(
        "2025-01-01",
        periods=40,
        freq="D"
    )

    data = pd.DataFrame({"date": dates})

    for col in updater.PRICE_COLUMNS:
        data[col] = 100.0

    data["is_interpolated"] = False
    data["source_pdf"] = data["date"].dt.strftime("https://example.test/price_report_%Y%m%d_e.pdf")

    return data


@pytest.fixture
def test_environment(
    tmp_path, monkeypatch, sample_data
):

    cleaned_file = tmp_path / "cleaned_prices.csv"

    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()

    sample_data.to_csv(
        cleaned_file,
        index=False
    )

    monkeypatch.setattr(
        updater, "CLEANED_FILE", cleaned_file
    )

    monkeypatch.setattr(
        updater, "BACKUP_DIR", backup_dir
    )

    return cleaned_file, backup_dir


def make_new_row(sample_data):

    row = sample_data.tail(1).copy()

    row["date"] += pd.Timedelta(days=1)

    return row


def test_valid_dataset(sample_data):

    updater.validate_dataset(sample_data)


def test_duplicate_dates(sample_data):

    duplicate = pd.concat([
        sample_data,
        sample_data.tail(1)
    ])

    with pytest.raises(ValueError):
        updater.validate_dataset(duplicate)


def test_date_gap(sample_data):

    invalid = sample_data.drop(index=10)

    with pytest.raises(ValueError):
        updater.validate_dataset(invalid)


def test_invalid_price(sample_data):

    invalid = sample_data.copy()

    invalid.loc[
        10, updater.PRICE_COLUMNS[0]
    ] = -100

    with pytest.raises(ValueError):
        updater.validate_dataset(invalid)


def test_no_new_data(
    sample_data,
    test_environment,
    monkeypatch
):

    cleaned_file, backup_dir = test_environment

    original = cleaned_file.read_bytes()

    monkeypatch.setattr(
        updater,
        "download_dataset",
        lambda: sample_data.copy()
    )

    assert updater.update_dataset() is False

    assert cleaned_file.read_bytes() == original

    assert len(list(backup_dir.glob("*.csv"))) == 0


def test_successful_update(
    sample_data,
    test_environment,
    monkeypatch
):

    cleaned_file, backup_dir = test_environment

    original = cleaned_file.read_bytes()

    online_data = pd.concat([
        sample_data,
        make_new_row(sample_data)
    ], ignore_index=True)

    monkeypatch.setattr(
        updater,
        "download_dataset",
        lambda: online_data.copy()
    )

    assert updater.update_dataset() is True

    updated = pd.read_csv(cleaned_file)

    assert len(updated) == 41

    assert updated["date"].is_unique

    backups = list(backup_dir.glob("*.csv"))

    assert len(backups) == 1

    assert backups[0].read_bytes() == original


def test_failed_update_preserves_data(
    sample_data,
    test_environment,
    monkeypatch
):

    cleaned_file, backup_dir = test_environment

    original = cleaned_file.read_bytes()

    new_row = make_new_row(sample_data)

    new_row["date"] += pd.Timedelta(days=1)

    online_data = pd.concat([
        sample_data,
        new_row
    ], ignore_index=True)

    monkeypatch.setattr(
        updater,
        "download_dataset",
        lambda: online_data.copy()
    )

    with pytest.raises(ValueError):
        updater.update_dataset()

    assert cleaned_file.read_bytes() == original

    assert len(list(backup_dir.glob("*.csv"))) == 0