"""Copy only an approved verified bundle into a Git runner checkout."""
import json
import os
from pathlib import Path
import shutil
import tempfile
from weekly_retrain import BASE, STAGE, ACTIVE, DATA_PATH, names, digest, gate, MIN_NEW_OBSERVED

def promote(stage=STAGE,active=ACTIVE,data=DATA_PATH,report_path=BASE/"reports"/"weekly_retraining.json"):
    decision=json.loads((stage/"decision.json").read_text())
    if decision["decision"]!="promote":
        print("No model publication:",decision["decision"])
        return False
    if decision.get("evaluate_only") or decision["new_observed_dates"]<MIN_NEW_OBSERVED or not gate(decision["results"])[0]:
        raise ValueError("Invalid promotion decision")
    if digest(data)!=decision["dataset_sha256"]:
        raise ValueError("Dataset changed since evaluation")
    candidates=stage/"models"/"final_v5"
    for n in names():
        if digest(candidates/n)!=decision["artifact_sha256"][n] or digest(active/n)!=decision["active_artifact_sha256"][n]:
            raise ValueError("Model bundle changed since evaluation")
    # In CI this is an isolated checkout, not a running API. All 10 files and
    # the report are committed together; previous Git commit is the rollback.
    for n in names():
        fd,tmp=tempfile.mkstemp(dir=active,prefix=".",suffix=".tmp"); os.close(fd)
        try:
            shutil.copyfile(candidates/n,tmp)
            os.replace(tmp,active/n)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
    report_path.parent.mkdir(parents=True,exist_ok=True)
    report_path.write_text(json.dumps(decision,indent=2,allow_nan=False),encoding="utf-8")
    print("Approved bundle staged in checkout. Verify and commit together.")
    return True

if __name__=="__main__":
    promote()
