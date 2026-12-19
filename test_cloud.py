"""Live HTTP integration tests using only the cloud runtime dependencies."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
VEGETABLES = ("Tomato", "Carrot", "Beans", "Cabbage", "Brinjal")

class CloudHTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            cls.port = sock.getsockname()[1]
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.log = tempfile.TemporaryFile(mode="w+b")
        cls.addClassCleanup(cls.log.close)
        env = dict(os.environ, PORT=str(cls.port), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        cls.process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(cls.port), "--workers", "1"],
            cwd=ROOT, env=env, stdout=cls.log, stderr=subprocess.STDOUT,
        )
        cls.addClassCleanup(cls.stop_server)
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            if cls.process.poll() is not None:
                break
            try:
                with urlopen(cls.base + "/healthz", timeout=1) as response:
                    if response.status == 200:
                        return
            except OSError:
                time.sleep(0.2)
        cls.log.seek(0)
        raise RuntimeError("Cloud server failed to start: " + cls.log.read().decode(errors="replace"))

    @classmethod
    def stop_server(cls):
        if cls.process.poll() is None:
            cls.process.terminate()
            try:
                cls.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                cls.process.kill()
                cls.process.wait()

    def get_json(self, path):
        with urlopen(self.base + path, timeout=10) as response:
            self.assertEqual(response.status, 200)
            return json.load(response)

    def test_health_and_model_status(self):
        health = self.get_json("/healthz")
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["models_loaded"], 10)
        self.assertEqual(health["dataset_latest_date"], self.get_json("/api/dataset/status")["latest_date"])
        self.assertEqual(len(self.get_json("/api/models/status")["models"]), 10)

    def test_prediction_matrix(self):
        from datetime import date, timedelta
        from math import isfinite
        for vegetable in VEGETABLES:
            for horizon in (1,7):
                with self.subTest(vegetable=vegetable, days=horizon):
                    data = self.get_json(f"/api/predict/{vegetable}?days={horizon}")
                    self.assertEqual(data["vegetable"], vegetable)
                    self.assertEqual(data["forecast_days"], horizon)
                    self.assertEqual(date.fromisoformat(data["prediction_date"]), date.fromisoformat(data["last_recorded_date"]) + timedelta(days=horizon))
                    self.assertTrue(isfinite(data["predicted_price"]) and data["predicted_price"] >= 0)

    def test_history_matrix(self):
        for vegetable in VEGETABLES:
            for horizon in (7,30,90):
                with self.subTest(vegetable=vegetable, days=horizon):
                    self.assertEqual(len(self.get_json(f"/api/history/{vegetable}?days={horizon}")["prices"]), horizon)

    def test_invalid_request(self):
        for path, status in (("/api/predict/Apple",404),("/api/predict/Carrot?days=2",400),("/api/history/Carrot?days=1",400)):
            with self.subTest(path=path):
                with self.assertRaises(HTTPError) as error:
                    self.get_json(path)
                self.assertEqual(error.exception.code,status)

if __name__ == "__main__":
    unittest.main()
