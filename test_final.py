"""Standard-library tests for final model, leakage controls and API compatibility."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
import app
import update_dataset as updater
from forecast_features import DATA_PATH, VEGETABLES, PRICE_COLUMNS, make_features, supervised, validate_and_annotate
from train_final import before_origin

class FinalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = validate_and_annotate(pd.read_csv(DATA_PATH))
        cls.client = TestClient(app.app)

    def test_provenance(self):
        self.assertTrue((self.data.source_date <= self.data.date).all())
        self.assertGreater(self.data.observed.sum(), 0)
        self.assertGreater((~self.data.observed).sum(), 0)
        invalid = self.data.copy()
        invalid.loc[0, "source_pdf"] = "https://example.test/price_report_20990101_e.pdf"
        with self.assertRaises(ValueError): validate_and_annotate(invalid)

    def test_labels_and_features_causal(self):
        for days in (1,7):
            for veg in VEGETABLES:
                rows,cols=supervised(self.data,veg,days)
                self.assertTrue(rows.target_observed.all())
                self.assertTrue((rows.target_date - rows.origin_date).eq(pd.Timedelta(days=days)).all())
                # Truncating all future rows must not change the origin feature vector.
                full=make_features(self.data,veg,days).iloc[500]
                prefix=make_features(self.data.iloc[:501],veg,days).iloc[-1]
                np.testing.assert_allclose(full.to_numpy(float),prefix.to_numpy(float))
                cut=rows.origin_date.iloc[300]
                self.assertTrue(before_origin(rows,cut).target_date.lt(cut).all())

    def test_predictions_all_vegetables(self):
        for days in (1,7):
            for veg in VEGETABLES:
                response=self.client.get(f"/api/predict/{veg}",params={"days":days})
                self.assertEqual(response.status_code,200,response.text)
                result=response.json()
                self.assertEqual(result["forecast_days"],days)
                self.assertEqual(result["vegetable"],veg)
                self.assertEqual(result["market"],"Dambulla")
                self.assertEqual(result["unit"],"kg")
                self.assertTrue(np.isfinite(result["predicted_price"]))
                self.assertGreaterEqual(result["predicted_price"],0)
                self.assertEqual((pd.Timestamp(result["prediction_date"])-pd.Timestamp(result["last_recorded_date"])).days,days)

    def test_history(self):
        for veg in VEGETABLES:
            for days in (7,30,90):
                response=self.client.get(f"/api/history/{veg}",params={"days":days})
                self.assertEqual(response.status_code,200,response.text)
                self.assertEqual(len(response.json()["prices"]),days)

    def test_invalid_parameters(self):
        self.assertEqual(self.client.get("/api/predict/Apple").status_code,404)
        self.assertEqual(self.client.get("/api/predict/Tomato?days=3").status_code,400)
        self.assertEqual(self.client.get("/api/history/Tomato?days=3").status_code,400)

    def test_status(self):
        ds=self.client.get("/api/dataset/status").json()
        self.assertEqual(ds["total_records"],len(self.data))
        self.assertEqual(ds["observed_records"],int(self.data.observed.sum()))
        self.assertEqual(len(self.client.get("/api/models/status").json()["models"]),10)

    def test_update_success_and_no_change(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"cleaned_prices.csv"; backups=Path(folder)/"backups"; backups.mkdir()
            full=pd.read_csv(DATA_PATH)
            full.iloc[:-1].to_csv(path,index=False)
            original=path.read_bytes()
            with patch.object(updater,"CLEANED_FILE",path),patch.object(updater,"BACKUP_DIR",backups),patch.object(updater,"download_dataset",return_value=full):
                self.assertTrue(updater.update_dataset())
                self.assertEqual(len(pd.read_csv(path)),len(full))
                self.assertEqual(len(list(backups.glob("*.csv"))),1)
                self.assertEqual(next(backups.glob("*.csv")).read_bytes(),original)
                current=path.read_bytes()
                self.assertFalse(updater.update_dataset())
                self.assertEqual(path.read_bytes(),current)

    def test_update_gap_keeps_original(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"cleaned_prices.csv"; backups=Path(folder)/"backups"; backups.mkdir()
            full=pd.read_csv(DATA_PATH)
            full.iloc[:-2].to_csv(path,index=False)
            original=path.read_bytes()
            broken=full.drop(index=len(full)-2)
            with patch.object(updater,"CLEANED_FILE",path),patch.object(updater,"BACKUP_DIR",backups),patch.object(updater,"download_dataset",return_value=broken):
                with self.assertRaises(ValueError): updater.update_dataset()
                self.assertEqual(path.read_bytes(),original)
                self.assertFalse(list(backups.glob("*.csv")))

if __name__=="__main__":
    unittest.main()
