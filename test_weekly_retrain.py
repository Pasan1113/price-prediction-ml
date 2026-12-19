import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import pandas as pd
import weekly_retrain as w
from promote_retrained import promote

def result_rows(candidate=10,incumbent=11,baseline=12):
    return [{"vegetable":v,"days":h,"candidate_mae":candidate,"incumbent_mae":incumbent,
             "baseline_mae":baseline,"n":35} for h in (1,7) for v in w.VEGETABLES]

class WeeklyTests(unittest.TestCase):
    def test_gate_pass(self):
        self.assertTrue(w.gate(result_rows())[0])
    def test_gate_reject_series(self):
        rows=result_rows(); rows[0]["candidate_mae"]=99
        self.assertFalse(w.gate(rows)[0])
    def test_gate_reject_aggregate(self):
        self.assertFalse(w.gate(result_rows(candidate=11.2,incumbent=11))[0])
    def test_gate_invalid_metrics(self):
        rows=result_rows(); rows[0]["candidate_mae"]=float("nan")
        with self.assertRaises(ValueError): w.gate(rows)
    def test_gate_requires_all_series(self):
        with self.assertRaises(ValueError): w.gate(result_rows()[:-1])
    def test_gate_requires_enough_samples(self):
        rows=result_rows(); rows[0]["n"]=29
        with self.assertRaises(ValueError): w.gate(rows)
    def test_purged_targets(self):
        rows=pd.DataFrame({"target_date":pd.date_range("2025-01-01",periods=5)})
        cutoff=pd.Timestamp("2025-01-04")
        self.assertEqual(len(w.before_origin(rows,cutoff)),3)
    def test_skip_unchanged_data(self):
        with tempfile.TemporaryDirectory() as folder:
            stage=Path(folder)/"stage"
            data=w.validate_and_annotate(pd.read_csv(w.DATA_PATH))
            with patch.object(w,"STAGE",stage),patch.object(w,"load_incumbents",return_value=({},data.date.max())):
                r=w.prepare()
            self.assertEqual(r["decision"],"skipped_insufficient_new_data")
            self.assertFalse((stage/"models").exists())
    def test_promotion_safety(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); stage=root/"stage"; candidate=stage/"models"/"final_v5"
            candidate.mkdir(parents=True); active=root/"active"; active.mkdir()
            data=root/"data.csv"; data.write_text("data")
            out=root/"report.json"
            for n in w.names():
                (active/n).write_bytes(b"old"); (candidate/n).write_bytes(b"new")
            report={"decision":"promote","evaluate_only":False,"dataset_sha256":w.digest(data),
                    "new_observed_dates":4,"results":result_rows(),
                    "artifact_sha256":{n:w.digest(candidate/n) for n in w.names()},
                    "active_artifact_sha256":{n:w.digest(active/n) for n in w.names()}}
            def write(): (stage/"decision.json").write_text(json.dumps(report))
            for status in ("evaluation_only","rejected_quality_gate","skipped_insufficient_new_data"):
                report["decision"]=status;write()
                self.assertFalse(promote(stage,active,data,out))
                self.assertTrue(all((active/n).read_bytes()==b"old" for n in w.names()))
            report["decision"]="promote";write()
            (candidate/w.names()[0]).write_bytes(b"tampered")
            with self.assertRaises(ValueError): promote(stage,active,data,out)
            self.assertTrue(all((active/n).read_bytes()==b"old" for n in w.names()))
            (candidate/w.names()[0]).write_bytes(b"new")
            data.write_text("changed data")
            with self.assertRaises(ValueError): promote(stage,active,data,out)
            self.assertTrue(all((active/n).read_bytes()==b"old" for n in w.names()))
            data.write_text("data")
            self.assertTrue(promote(stage,active,data,out))
            self.assertTrue(all((active/n).read_bytes()==b"new" for n in w.names()))
            self.assertTrue(out.exists())

if __name__=="__main__":
    unittest.main()
