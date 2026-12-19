"""Read-only AgriLanka cloud monitor (Python 3.12+, standard library)."""
import argparse
import csv
from datetime import date, datetime, timedelta, timezone
import json
import math
from pathlib import Path
import sys
import time
from urllib.request import Request, build_opener, HTTPRedirectHandler

VEGETABLES = ("Tomato", "Carrot", "Beans", "Cabbage", "Brinjal")
CLOUD_URL = "https://agrilanka-price-prediction.onrender.com"
SL = timezone(timedelta(hours=5, minutes=30))
ROOT = Path(__file__).resolve().parent.parent

def require(condition, message):
    if not condition:
        raise ValueError(message)

def number(value):
    return type(value) in (int, float) and math.isfinite(value)

def day(value):
    return date.fromisoformat(value)

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

def http_get(path):
    opener = build_opener(NoRedirect())
    with opener.open(Request(CLOUD_URL + path, headers={"Accept": "application/json"}), timeout=100) as res:
        return json.load(res)

def read_expected(root):
    with (root / "data/cleaned_prices.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    require(bool(rows), "Repository dataset empty")
    last = max(rows, key=lambda row: day(row["date"]))
    expected = {
        "latest": day(last["date"]), "rows": len(rows),
        "prices": {v: float(last[f"wholesale_dambulla_{v}"]) for v in VEGETABLES},
        "model_date": None,
    }
    report = root / "reports/weekly_retraining.json"
    if report.exists():
        data = json.loads(report.read_text(encoding="utf-8"))
        require(data["decision"] == "promote", "Unexpected promotion report decision")
        expected["model_date"] = day(data["dataset_latest"])
    return expected

def common(payload, veg):
    require(payload["vegetable"] == veg and payload["market"] == "Dambulla"
            and payload["price_type"] == "Wholesale" and payload["currency"] == "LKR"
            and payload["unit"] == "kg", f"Wrong response metadata for {veg}")

def monitor(get, expected, today, source_warn_days=3, model_warn_days=21):
    warnings = []
    ds = get("/api/dataset/status")
    latest, source = day(ds["latest_date"]), day(ds["latest_source_date"])
    require(ds["status"] == "ready" and not ds.get("reload_error"), "Dataset not ready")
    require(type(ds["total_records"]) is int and ds["total_records"] >= 90, "Invalid row count")
    require(type(ds["observed_records"]) is int and type(ds["carried_forward_records"]) is int
            and ds["observed_records"] > 0 and ds["carried_forward_records"] >= 0
            and ds["observed_records"] + ds["carried_forward_records"] == ds["total_records"],
            "Invalid source counts")
    require(source <= latest <= today, "Invalid/future dataset date")
    require(latest >= expected["latest"], "Render dataset is behind GitHub")
    if latest == expected["latest"]:
        require(ds["total_records"] == expected["rows"], "Render row count differs from GitHub")
    else:
        warnings.append("Render is ahead of checked-out GitHub snapshot; rerun for exact comparison.")
    if (today - source).days > source_warn_days:
        warnings.append(f"Latest observed source price is {(today-source).days} days old. Check daily workflow/CBSL; missing reports are not automatically failures.")
    health = get("/healthz")
    require(health["status"] == "ok" and health["models_loaded"] == 10, "Health/model count invalid")
    require(day(health["dataset_latest_date"]) == latest, "Dataset changed during monitor")
    model = get("/api/models/status")
    require(day(model["dataset_latest_date"]) == latest, "Dataset changed during monitor")
    pairs = {(m["vegetable"], m["forecast_days"]) for m in model["models"]}
    require(len(model["models"]) == 10 and pairs == {(v,h) for v in VEGETABLES for h in (1,7)}, "Model coverage invalid")
    cutoffs = {day(m["trained_through"]) for m in model["models"]}
    require(len(cutoffs) == 1, "Inconsistent model training dates")
    cutoff = next(iter(cutoffs))
    require(cutoff <= latest, "Model date after dataset")
    if expected["model_date"]:
        require(cutoff >= expected["model_date"], "Render models older than promoted GitHub bundle")
        if cutoff > expected["model_date"]:
            warnings.append("Render models are newer than checked-out promotion report.")
    if (today-cutoff).days > model_warn_days:
        warnings.append(f"Model training date is {(today-cutoff).days} days old; review weekly training decisions. Rejected candidates may be expected.")
    methods = {}
    for m in model["models"]:
        require(isinstance(m["selected_method"], str) and bool(m["selected_method"]) and number(m["cv_mae"]) and m["cv_mae"] >= 0, "Invalid model metadata")
        methods[(m["vegetable"],m["forecast_days"])] = m["selected_method"]
    count = 0
    for veg in VEGETABLES:
        current = None
        for horizon in (1,7):
            p = get(f"/api/predict/{veg}?days={horizon}")
            common(p,veg)
            require(p["forecast_days"] == horizon and day(p["last_recorded_date"]) == latest and day(p["prediction_date"]) == latest + timedelta(days=horizon), f"Invalid forecast date/horizon: {veg} {horizon}")
            require(number(p["current_price"]) and p["current_price"] > 0 and number(p["predicted_price"]) and p["predicted_price"] >= 0, f"Invalid forecast price: {veg}")
            if current is not None:
                require(p["current_price"] == current, f"Inconsistent current price: {veg}")
            current = p["current_price"]
            if latest == expected["latest"]:
                require(abs(current - expected["prices"][veg]) <= 0.011, f"Current price differs from GitHub: {veg}")
            count += 1
        for horizon in (7,30,90):
            p = get(f"/api/history/{veg}?days={horizon}")
            common(p,veg)
            prices = p["prices"]
            require(p["history_days"] == horizon and p["total_records"] == horizon and len(prices) == horizon, f"Invalid history count: {veg} {horizon}")
            require(day(p["start_date"]) == latest-timedelta(days=horizon-1) and day(p["end_date"]) == latest, f"Invalid history range: {veg}")
            for i, point in enumerate(prices):
                require(day(point["date"]) == latest-timedelta(days=horizon-1-i) and number(point["price"]) and point["price"] > 0, f"Invalid history point: {veg}")
            require(prices[-1]["price"] == current == p["current_price"], f"History and prediction price differ: {veg}")
            count += 1
    return {"status": "PASS_WITH_WARNINGS" if warnings else "PASS", "latest_date": str(latest),
            "source_date": str(source), "records": ds["total_records"], "trained_through": str(cutoff),
            "models": len(methods), "endpoint_checks": count, "warnings": warnings}

def summary(result):
    lines = ["## AgriLanka cloud monitoring", "", f"Status: **{result['status']}**", ""]
    for key in ("latest_date","source_date","records","trained_through","models","endpoint_checks"):
        if key in result:
            lines.append(f"- {key.replace('_',' ').title()}: {result[key]}")
    for warning in result.get("warnings",[]):
        lines.append(f"- Warning: {warning}")
    if "error" in result:
        lines.append(f"- Failure: {result['error']}")
    return "\n".join(lines)+"\n"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,default=ROOT)
    p.add_argument("--source-warn-days",type=int,default=3)
    p.add_argument("--model-warn-days",type=int,default=21)
    p.add_argument("--attempts",type=int,choices=(1,2),default=2)
    p.add_argument("--summary",type=Path)
    args=p.parse_args()
    result={"status":"FAIL","error":"No attempt completed"}
    for attempt in range(args.attempts):
        try:
            expected=read_expected(args.repo)
            result=monitor(http_get,expected,datetime.now(SL).date(),args.source_warn_days,args.model_warn_days)
            break
        except Exception as e:
            result={"status":"FAIL","error":f"{type(e).__name__}: {str(e)[:300]}"}
            print(f"Attempt {attempt+1}: {result['error']}",file=sys.stderr,flush=True)
            if attempt+1<args.attempts:
                time.sleep(30)
    print(summary(result))
    if args.summary:
        with args.summary.open("a",encoding="utf-8") as f:
            f.write(summary(result))
    return int(result["status"]=="FAIL")

if __name__=="__main__":
    raise SystemExit(main())
