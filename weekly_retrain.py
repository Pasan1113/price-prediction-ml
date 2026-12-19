"""Stage a coherent, source-aware model bundle; never overwrite deployed files."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit
from forecast_features import DATA_PATH, VEGETABLES, validate_and_annotate, supervised
from train_final import CANDIDATES, before_origin, fit, predict, metrics

BASE = Path(__file__).resolve().parent
ACTIVE = BASE / "models" / "final_v5"
STAGE = BASE / ".retraining"
MIN_NEW_OBSERVED = 3
HOLDOUT_DAYS = 90
MIN_HOLDOUT = 30
PER_SERIES_TOLERANCE = 0.05

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def names():
    return [f"{v.lower()}_{h}day.pkl" for h in (1,7) for v in VEGETABLES]

def load_incumbents(active):
    bundles = {n: joblib.load(active/n) for n in names()}
    dates = {a["trained_through"] for a in bundles.values()}
    hashes = {a["data_sha256"] for a in bundles.values()}
    if len(dates)!=1 or len(hashes)!=1:
        raise ValueError("Existing model bundle is inconsistent")
    for h in (1,7):
        for v in VEGETABLES:
            n=f"{v.lower()}_{h}day.pkl"; a=bundles[n]
            if a["vegetable"]!=v or a["forecast_days"]!=h or a["sklearn_version"]!=sklearn.__version__ or a["prediction_type"]!="delta":
                raise ValueError(f"Invalid incumbent metadata: {n}")
    return bundles, pd.Timestamp(next(iter(dates)))

def refit_incumbent(artifact, train, features):
    if artifact["features"]!=features:
        raise ValueError("Incumbent feature order differs from current features")
    return None if artifact["model"] is None else clone(artifact["model"]).fit(train[features],train.target_price-train.current_price)

def gate(results):
    """Guard all ten series; no post-holdout candidate switching."""
    if len(results)!=10 or {(r["vegetable"],r["days"]) for r in results}!={(v,h) for v in VEGETABLES for h in (1,7)}:
        raise ValueError("Incomplete evaluation matrix")
    for r in results:
        vals=[r[k] for k in ("candidate_mae","incumbent_mae","baseline_mae")]
        if not np.isfinite(vals).all() or min(vals)<0 or r["n"]<MIN_HOLDOUT:
            raise ValueError("Invalid evaluation metrics")
    # Up to 5% (minimum absolute 1 LKR/kg to handle near-zero errors).
    for r in results:
        r["passed"] = all(r["candidate_mae"] <= r[k] + max(1.0,PER_SERIES_TOLERANCE*r[k])
                          for k in ("incumbent_mae","baseline_mae"))
    # Equal weight to each vegetable/horizon relative to its baseline error.
    cand=float(np.mean([r["candidate_mae"]/max(r["baseline_mae"],1.0) for r in results]))
    inc=float(np.mean([r["incumbent_mae"]/max(r["baseline_mae"],1.0) for r in results]))
    return all(r["passed"] for r in results) and cand<=inc+1e-9, cand, inc

def write_report(stage,report):
    (stage/"decision.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print("RETRAIN STATUS:",report["decision"],flush=True)

def prepare(evaluate_only=False):
    # Fixed, ignored stage within this project. Never delete active model files.
    if STAGE.exists():
        if STAGE.is_symlink() or not STAGE.is_dir():
            raise ValueError("Invalid staging directory")
        shutil.rmtree(STAGE)
    STAGE.mkdir()
    data_hash=digest(DATA_PATH)
    d=validate_and_annotate(pd.read_csv(DATA_PATH))
    previous, trained=load_incumbents(ACTIVE)
    latest=d.date.max()
    if latest<trained:
        raise ValueError("Dataset is older than deployed models")
    fresh=int((d.observed & d.date.gt(trained)).sum())
    report={"decision":"pending","evaluate_only":evaluate_only,"dataset_sha256":data_hash,
            "dataset_latest":str(latest.date()),"incumbent_trained_through":str(trained.date()),
            "new_observed_dates":fresh,"minimum_new_observed_dates":MIN_NEW_OBSERVED,
            "holdout_calendar_days":HOLDOUT_DAYS,"per_series_tolerance":PER_SERIES_TOLERANCE,
            "evaluation":"Retrospective; current configuration refit on same pre-holdout data; report-day labels only"}
    if fresh<MIN_NEW_OBSERVED and not evaluate_only:
        report["decision"]="skipped_insufficient_new_data"; write_report(STAGE,report); return report
    cutoff=latest-pd.Timedelta(days=HOLDOUT_DAYS-1)
    report["holdout_start_origin"]=str(cutoff.date())
    target=STAGE/"models"/"final_v5"; target.mkdir(parents=True)
    results=[]
    for h in (1,7):
        for v in VEGETABLES:
            rows,features=supervised(d,v,h)
            dev=before_origin(rows,cutoff)
            hold=rows.loc[rows.origin_date.ge(cutoff)]
            if len(dev)<200 or len(hold)<MIN_HOLDOUT:
                raise ValueError(f"Insufficient training or holdout targets: {v} {h}d")
            folds=list(TimeSeriesSplit(n_splits=4).split(dev))
            scores=[]
            for method,params in CANDIDATES:
                errors=[]
                for ti,vi in folds:
                    val=dev.iloc[vi]
                    train=before_origin(dev.iloc[ti],val.origin_date.iloc[0])
                    p=predict(fit(method,params,train,features),val,features)
                    errors.extend(np.abs(val.target_price.to_numpy()-p))
                scores.append(float(np.mean(errors)))
            chosen=int(np.argmin(scores)); method,params=CANDIDATES[chosen]
            candidate=fit(method,params,dev,features)
            fname=f"{v.lower()}_{h}day.pkl"; incumbent=previous[fname]
            incumbent_refit=refit_incumbent(incumbent,dev,features)
            cm=metrics(hold,predict(candidate,hold,features))
            im=metrics(hold,predict(incumbent_refit,hold,features))
            bm=metrics(hold,hold.current_price.to_numpy())
            # Actual frozen incumbent on genuinely later forecast origins (monitoring only).
            unseen=rows.loc[rows.origin_date.ge(trained)&rows.target_date.gt(trained)]
            actual=metrics(unseen,predict(incumbent["model"],unseen,features)) if len(unseen) else None
            results.append({"vegetable":v,"days":h,"method":method,"cv_mae":scores[chosen],
                            "incumbent_method":incumbent["selected_method"],"candidate_mae":cm["mae"],
                            "candidate_rmse":cm["rmse"],"candidate_mape":cm["mape"],"incumbent_mae":im["mae"],
                            "baseline_mae":bm["mae"],"n":cm["n"],"frozen_incumbent_new_metrics":actual})
            # Final candidate is refitted using all available observed labels, only after evaluation.
            artifact={"model":fit(method,params,rows,features),"features":features,"vegetable":v,
                      "forecast_days":h,"selected_method":method,"prediction_type":"delta","trained_through":str(latest.date()),
                      "sklearn_version":sklearn.__version__,"data_sha256":data_hash,"cv_mae":scores[chosen]}
            joblib.dump(artifact,target/fname,compress=3)
            print(f"{v} {h}d | candidate {cm['mae']:.2f} | incumbent {im['mae']:.2f} | baseline {bm['mae']:.2f}",flush=True)
    passed,cand,inc=gate(results)
    report.update(results=results,gate_passed=passed,normalized_candidate_mae=cand,normalized_incumbent_mae=inc)
    if digest(DATA_PATH)!=data_hash:
        raise ValueError("Dataset changed during training")
    # Smoke test all ten artifacts in a separate mini-project using the same dataset.
    (STAGE/"data").mkdir()
    shutil.copy2(DATA_PATH,STAGE/"data"/"cleaned_prices.csv")
    for name in ("app.py","forecast_features.py","verify_cloud.py","test_cloud.py"):
        shutil.copy2(BASE/name,STAGE/name)
    subprocess.run([sys.executable,"verify_cloud.py"],cwd=STAGE,check=True)
    subprocess.run([sys.executable,"-m","unittest","-v","test_cloud"],cwd=STAGE,check=True)
    report["artifact_sha256"]={n:digest(target/n) for n in names()}
    report["active_artifact_sha256"]={n:digest(ACTIVE/n) for n in names()}
    report["decision"]="evaluation_only" if evaluate_only else ("promote" if passed else "rejected_quality_gate")
    write_report(STAGE,report)
    return report

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--evaluate-only",action="store_true",help="Train and test staged candidates even without new data; never approve publication")
    args=parser.parse_args()
    prepare(args.evaluate_only)
