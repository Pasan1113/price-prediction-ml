"""Reproducible final training, source-aware labels and date-purged validation."""
import argparse
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from forecast_features import DATA_PATH, VEGETABLES, validate_and_annotate, supervised
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
CANDIDATES = [
    ("Baseline", {}),
    ("Random Forest", {"n_estimators":80, "max_depth":3, "min_samples_leaf":8}),
    ("Random Forest", {"n_estimators":100, "max_depth":6, "min_samples_leaf":5}),
    ("Random Forest", {"n_estimators":100, "max_depth":10, "min_samples_leaf":3}),
    ("Gradient Boosting", {"n_estimators":60,"learning_rate":0.03,"max_depth":1,"min_samples_leaf":8}),
    ("Gradient Boosting", {"n_estimators":100,"learning_rate":0.03,"max_depth":2,"min_samples_leaf":5}),
    ("Gradient Boosting", {"n_estimators":100,"learning_rate":0.05,"max_depth":2,"min_samples_leaf":8}),
]

def fit(method, params, train, features):
    if method == "Baseline":
        return None
    if method == "Random Forest":
        model = RandomForestRegressor(random_state=42, n_jobs=2, **params)
    else:
        model = GradientBoostingRegressor(loss="absolute_error", random_state=42, **params)
    return model.fit(train[features], train.target_price - train.current_price)

def predict(model, rows, features):
    baseline = rows.current_price.to_numpy()
    return baseline if model is None else np.maximum(0, baseline + model.predict(rows[features]))

def metrics(rows, p):
    y = rows.target_price.to_numpy()
    e = y - p
    return {"mae":float(np.abs(e).mean()),"rmse":float(np.sqrt((e**2).mean())), "mape":float(100*np.mean(np.abs(e/y))), "n":len(y)}

def before_origin(rows, first_origin):
    # For a forecast origin, only known labels strictly earlier than that origin.
    return rows.loc[rows.target_date < first_origin]

def train_all(historical_end):
    d = validate_and_annotate(pd.read_csv(DATA_PATH))
    old_end = pd.Timestamp(historical_end)
    historical = d.loc[d.date <= old_end]
    cutoff = historical.date.iloc[int(len(historical)*0.8)]
    output = BASE / "reports"; output.mkdir(exist_ok=True)
    model_dir = BASE / "models" / "final_v5"; model_dir.mkdir(parents=True,exist_ok=True)
    all_scores=[]; summary=[]; preds=[]
    audit = {"records":len(d),"start_date":str(d.date.min().date()),"end_date":str(d.date.max().date()),
             "same_day_observations":int(d.observed.sum()),"carried_forward":int((~d.observed).sum()),
             "flagged_interpolated":int(d.is_interpolated.astype(str).str.lower().eq("true").sum()),
             "historical_cutoff":str(old_end.date()),"retrospective_test_start":str(cutoff.date()),
             "sha256":hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),"sklearn_version":sklearn.__version__}
    (output/"dataset_audit.json").write_text(json.dumps(audit,indent=2))
    for days in (1,7):
        for veg in VEGETABLES:
            rows, features = supervised(d, veg, days)
            dev = before_origin(rows, cutoff)
            historical_test = rows.loc[rows.origin_date.ge(cutoff) & rows.target_date.le(old_end)]
            new_test = rows.loc[rows.origin_date.ge(old_end) & rows.target_date.gt(old_end)]
            if min(len(dev),len(historical_test),len(new_test)) == 0:
                raise ValueError("Insufficient data for evaluation windows")
            cv = list(TimeSeriesSplit(n_splits=4).split(dev))
            candidate_results=[]
            for method, params in CANDIDATES:
                val_abs=[]
                for fi,vi in cv:
                    val=dev.iloc[vi]
                    train=before_origin(dev.iloc[fi],val.origin_date.iloc[0])
                    model=fit(method,params,train,features)
                    val_abs.extend(np.abs(val.target_price.to_numpy()-predict(model,val,features)))
                score=float(np.mean(val_abs))
                candidate_results.append((score,method,params))
                all_scores.append({"vegetable":veg,"days":days,"method":method,"parameters":json.dumps(params),"cv_mae":score})
            # Stable baseline-first tie break; no test data affects selection.
            winner=min(candidate_results,key=lambda r:r[0])
            score,method,params=winner
            baseline_cv=candidate_results[0][0]
            historical_model=fit(method,params,dev,features)
            hpred=predict(historical_model,historical_test,features)
            # Freeze a model using only labels through the original dataset endpoint
            # before evaluating newly downloaded observations.
            recent_train=rows.loc[rows.target_date.le(old_end)]
            recent_model=fit(method,params,recent_train,features)
            npred=predict(recent_model,new_test,features)
            h=metrics(historical_test,hpred); b=metrics(historical_test,historical_test.current_price.to_numpy())
            n=metrics(new_test,npred); nb=metrics(new_test,new_test.current_price.to_numpy())
            summary.append({"vegetable":veg,"days":days,"method":method,"parameters":json.dumps(params),
                "cv_mae":score,"baseline_cv_mae":baseline_cv,
                **{"test_"+k:v for k,v in h.items()},"test_baseline_mae":b["mae"],
                **{"new_"+k:v for k,v in n.items()},"new_baseline_mae":nb["mae"]})
            for period,frame,forecast in [("retrospective",historical_test,hpred),("new_data",new_test,npred)]:
                for (_,row),p in zip(frame.iterrows(),forecast):
                    preds.append({"vegetable":veg,"days":days,"period":period,"origin_date":row.origin_date,"target_date":row.target_date,
                                  "actual":row.target_price,"predicted":p,"baseline":row.current_price})
            final_model=fit(method,params,rows,features)
            artifact={"model":final_model,"features":features,"vegetable":veg,"forecast_days":days,
                      "selected_method":method,"prediction_type":"delta","trained_through":str(d.date.max().date()),
                      "sklearn_version":sklearn.__version__,"data_sha256":audit["sha256"],"cv_mae":score}
            joblib.dump(artifact,model_dir/f"{veg.lower()}_{days}day.pkl",compress=3)
            print(f"{veg} {days}d: {method} | CV={score:.2f} | test={h['mae']:.2f} | new={n['mae']:.2f}",flush=True)
    pd.DataFrame(summary).to_csv(output/"final_metrics.csv",index=False,float_format="%.5f")
    pd.DataFrame(all_scores).to_csv(output/"cv_candidates.csv",index=False,float_format="%.5f")
    p=pd.DataFrame(preds);p.to_csv(output/"predictions.csv",index=False,float_format="%.5f")
    for days in (1,7):
        fig,axs=plt.subplots(5,1,figsize=(13,12),sharex=True,layout="constrained")
        for ax,veg in zip(axs,VEGETABLES):
            plot=p[(p.days==days)&(p.vegetable==veg)]
            ax.plot(pd.to_datetime(plot.target_date),plot.actual,label="Reported actual",color="#263238",linewidth=1.5)
            ax.plot(pd.to_datetime(plot.target_date),plot.predicted,label="Selected model",color="#009688",linewidth=1.1)
            ax.axvline(old_end,color="#d97706",linestyle="--",linewidth=1)
            ax.set_ylabel(veg+"\nLKR/kg")
            ax.grid(alpha=.2)
        axs[0].legend(loc="upper left",ncol=2)
        fig.suptitle(f"AgriLanka {days}-day forecasts | report-day targets only\nDashed line: original dataset end")
        fig.savefig(output/f"actual_vs_predicted_{days}day.png",dpi=150)
        plt.close(fig)
    print(json.dumps(audit,indent=2))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--historical-end",default="2026-11-23",help="Original dataset end; subsequent data form a separate check")
    train_all(parser.parse_args().historical_end)
