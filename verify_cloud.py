"""Cloud build-time check using only production runtime dependencies."""
from datetime import date, timedelta
from math import isfinite
import app

def verify():
    ds = app.dataset_status()
    latest = date.fromisoformat(ds["latest_date"])
    assert ds["status"] == "ready"
    assert ds["total_records"] >= 31
    assert app.health()["models_loaded"] == 10
    artifacts = [m for v in app.models.values() for m in v.values()]
    assert len({m["trained_through"] for m in artifacts}) == 1
    assert len({m["data_sha256"] for m in artifacts}) == 1
    assert all(date.fromisoformat(m["trained_through"]) <= latest for m in artifacts)
    for v in app.vegetables:
        for days in (1, 7):
            result = app.predict_price(v, days)
            assert result["vegetable"] == v
            assert result["forecast_days"] == days
            assert date.fromisoformat(result["prediction_date"]) == latest + timedelta(days=days)
            assert isfinite(result["predicted_price"]) and result["predicted_price"] >= 0
        history = app.get_price_history(v, 7)
        assert len(history["prices"]) == 7
    print(f"Cloud readiness verified: {len(artifacts)} models, {ds['total_records']} records, latest {latest}")

if __name__ == "__main__":
    verify()
