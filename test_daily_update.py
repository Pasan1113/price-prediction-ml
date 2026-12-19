"""Offline daily-update validation tests; never modify the project's real dataset."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from urllib.error import URLError
import pandas as pd
import update_dataset as u

def make_data(count=40):
    dates = pd.date_range("2025-01-01", periods=count, freq="D")
    data = pd.DataFrame({"date":dates})
    for col in u.PRICE_COLUMNS:
        data[col] = 100.0
    data["is_interpolated"] = False
    data["source_pdf"] = dates.strftime("https://example.test/price_report_%Y%m%d_e.pdf")
    return data

class DailyUpdateTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)/"cleaned_prices.csv"
        self.backup = Path(directory.name)/"backups"
        self.old = make_data()
        self.old.to_csv(self.path,index=False,date_format="%Y-%m-%d")
        self.before = self.path.read_bytes()
        for key, value in (("CLEANED_FILE",self.path),("BACKUP_DIR",self.backup)):
            p = patch.object(u,key,value); p.start(); self.addCleanup(p.stop)

    def run_update(self, data):
        with patch.object(u,"download_dataset",return_value=data):
            return u.update_dataset()

    def assert_unmodified(self):
        self.assertEqual(self.path.read_bytes(),self.before)
        self.assertFalse(list(self.backup.glob("*.csv")))
        self.assertFalse(list(self.path.parent.glob("*.tmp")))

    def assert_rejected(self,data):
        with self.assertRaises(ValueError): self.run_update(data)
        self.assert_unmodified()

    def test_successful_append_backup_and_idempotent(self):
        self.assertTrue(self.run_update(make_data(41)))
        result = pd.read_csv(self.path)
        self.assertEqual(len(result),41)
        self.assertEqual(result.date.iloc[-1],"2025-02-10")
        backups = list(self.backup.glob("*.csv"))
        self.assertEqual(len(backups),1)
        self.assertEqual(backups[0].read_bytes(),self.before)
        after = self.path.read_bytes()
        self.assertFalse(self.run_update(make_data(41)))
        self.assertEqual(self.path.read_bytes(),after)
        self.assertEqual(len(list(self.backup.glob("*.csv"))),1)

    def test_no_new_data(self):
        self.assertFalse(self.run_update(self.old.copy()))
        self.assert_unmodified()

    def test_invalid_new_price(self):
        data=make_data(41); data.loc[40,u.PRICE_COLUMNS[0]]=0
        self.assert_rejected(data)

    def test_missing_day(self):
        self.assert_rejected(make_data(42).drop(index=40))

    def test_duplicate_date(self):
        data=make_data(41); self.assert_rejected(pd.concat([data,data.tail(1)]))

    def test_historical_revision(self):
        data=make_data(41); data.loc[5,u.PRICE_COLUMNS[0]]=200
        self.assert_rejected(data)

    def test_older_upstream(self):
        self.assert_rejected(make_data(39))

    def test_upstream_missing_old_history(self):
        self.assert_rejected(make_data(41).iloc[1:])

    def test_bad_source_provenance(self):
        data=make_data(41)
        data.loc[40,"source_pdf"]="https://example.test/price_report_20250209_e.pdf"
        data.loc[40,u.PRICE_COLUMNS[0]]=110
        self.assert_rejected(data)

    def test_valid_carried_forward_day(self):
        data=make_data(41)
        data.loc[40,"source_pdf"]=data.loc[39,"source_pdf"]
        data.loc[40,"is_interpolated"]=True
        self.assertTrue(self.run_update(data))
        self.assertEqual(len(pd.read_csv(self.path)),41)

    def test_empty_source(self):
        self.assert_rejected(make_data(0))

    def test_network_failure_preserves_data(self):
        with patch.object(u,"download_dataset",side_effect=URLError("offline")):
            with self.assertRaises(URLError): u.update_dataset()
        self.assert_unmodified()

    def test_replace_failure_preserves_data(self):
        with patch.object(u.os,"replace",side_effect=OSError("write failed")):
            with self.assertRaises(OSError): self.run_update(make_data(41))
        self.assertEqual(self.path.read_bytes(),self.before)
        self.assertEqual(len(list(self.backup.glob("*.csv"))),1)
        self.assertFalse(list(self.path.parent.glob("*.tmp")))

if __name__ == "__main__":
    unittest.main()
