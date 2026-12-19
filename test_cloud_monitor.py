import unittest
from datetime import date,timedelta
from scripts.monitor_cloud import monitor, VEGETABLES, read_expected
from tempfile import TemporaryDirectory
from pathlib import Path
import json

LATEST=date(2026,12,18)
TODAY=date(2026,12,19)
def fixture():
    expected={"latest":LATEST,"rows":1444,"prices":{v:100 for v in VEGETABLES},"model_date":LATEST-timedelta(days=1)}
    data={
        "/api/dataset/status":{"status":"ready","reload_error":None,"latest_date":str(LATEST),"latest_source_date":str(LATEST),"total_records":1444,"observed_records":806,"carried_forward_records":638},
        "/healthz":{"status":"ok","models_loaded":10,"dataset_latest_date":str(LATEST)},
        "/api/models/status":{"dataset_latest_date":str(LATEST),"models":[{"vegetable":v,"forecast_days":h,"selected_method":"Baseline","trained_through":str(LATEST-timedelta(days=1)),"cv_mae":20} for v in VEGETABLES for h in (1,7)]},
    }
    for v in VEGETABLES:
        base={"vegetable":v,"market":"Dambulla","price_type":"Wholesale","currency":"LKR","unit":"kg","current_price":100}
        for h in (1,7):
            data[f"/api/predict/{v}?days={h}"]={**base,"forecast_days":h,"last_recorded_date":str(LATEST),"prediction_date":str(LATEST+timedelta(days=h)),"predicted_price":110}
        for h in (7,30,90):
            data[f"/api/history/{v}?days={h}"]={**base,"history_days":h,"total_records":h,"start_date":str(LATEST-timedelta(days=h-1)),"end_date":str(LATEST),"prices":[{"date":str(LATEST-timedelta(days=h-1-i)),"price":100} for i in range(h)]}
    return data,expected
class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.data,self.expected=fixture()
    def check(self):
        return monitor(self.data.__getitem__,self.expected,TODAY)
    def test_healthy(self):
        r=self.check()
        self.assertEqual(r["status"],"PASS")
        self.assertEqual(r["endpoint_checks"],25)
    def test_behind_git(self):
        self.expected["latest"]=TODAY
        with self.assertRaisesRegex(ValueError,"behind GitHub"): self.check()
    def test_ahead_warns(self):
        self.expected["latest"]=LATEST-timedelta(days=1)
        self.assertEqual(self.check()["status"],"PASS_WITH_WARNINGS")
    def test_reload_failure(self):
        self.data["/api/dataset/status"]["status"]="using_last_valid_dataset"
        with self.assertRaisesRegex(ValueError,"not ready"): self.check()
    def test_stale_source_warns(self):
        self.data["/api/dataset/status"]["latest_source_date"]="2026-12-10"
        self.assertEqual(self.check()["status"],"PASS_WITH_WARNINGS")
    def test_missing_model(self):
        self.data["/api/models/status"]["models"].pop()
        with self.assertRaisesRegex(ValueError,"coverage"): self.check()
    def test_old_model(self):
        self.expected["model_date"]=LATEST
        with self.assertRaisesRegex(ValueError,"older than promoted"): self.check()
    def test_forecast_bad_date(self):
        self.data["/api/predict/Tomato?days=1"]["prediction_date"]=str(LATEST)
        with self.assertRaisesRegex(ValueError,"forecast date"): self.check()
    def test_forecast_bad_number(self):
        self.data["/api/predict/Tomato?days=1"]["predicted_price"]=float("nan")
        with self.assertRaisesRegex(ValueError,"forecast price"): self.check()
    def test_history_wrong_date(self):
        self.data["/api/history/Carrot?days=30"]["prices"][5]["date"]=str(LATEST)
        with self.assertRaisesRegex(ValueError,"history point"): self.check()
    def test_wrong_repo_price(self):
        self.expected["prices"]["Tomato"]=111
        with self.assertRaisesRegex(ValueError,"differs from GitHub"): self.check()
    def test_expected_read(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"data").mkdir(); (root/"reports").mkdir()
            (root/"data/cleaned_prices.csv").write_text("date,"+",".join(f"wholesale_dambulla_{v}" for v in VEGETABLES)+"\n2026-12-18,1,2,3,4,5\n")
            (root/"reports/weekly_retraining.json").write_text(json.dumps({"decision":"promote","dataset_latest":"2026-12-17"}))
            actual=read_expected(root)
            self.assertEqual(actual["rows"],1)
            self.assertEqual(actual["prices"]["Brinjal"],5)
            self.assertEqual(actual["model_date"],date(2026,12,17))

if __name__=="__main__": unittest.main()
