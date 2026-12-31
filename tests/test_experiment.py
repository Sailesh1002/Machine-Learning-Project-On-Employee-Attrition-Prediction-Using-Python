import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from sklearn.metrics import confusion_matrix, f1_score

from attrition import data
from attrition.api import app
from attrition.metrics import ap_interval, operating_points, select_cutoff
from attrition.train import REPORT, candidates, pipeline, split


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y = data.load()

    def test_feature_allowlist(self):
        self.assertEqual(self.x.shape, (1470, 24))
        self.assertEqual(self.y.sum(), 237)
        self.assertFalse(
            set(self.x)
            & {"EmployeeNumber", "Age", "Gender", "MaritalStatus", "Attrition"}
        )

    def test_fail_closed_on_bad_cache(self):
        with (
            TemporaryDirectory() as d,
            patch.object(data, "CACHE", Path(d) / "bad.csv"),
        ):
            data.CACHE.write_bytes(b"bad csv")
            with self.assertRaisesRegex(ValueError, "checksum"):
                data.load()

    def test_disjoint_holdout(self):
        a, b, y, z = split(self.x, self.y)
        self.assertTrue(a.index.intersection(b.index).empty)
        self.assertEqual((len(a), len(b), sum(y), sum(z)), (1176, 294, 190, 47))

    def test_unseen_category(self):
        a, b, y, _ = split(self.x, self.y)
        fitted = pipeline(candidates()["logistic"][1]).fit(a, y)
        unseen = b.iloc[:1].assign(Department="Unknown")
        np.testing.assert_allclose(fitted.predict_proba(unseen).sum(axis=1), 1.0)


class MetricTests(unittest.TestCase):
    def test_all_thresholds_against_sklearn(self):
        truth = np.array([0, 1, 0, 1, 1])
        scores = np.array([0.12, 0.12, 0.65, 0.89, 1.0])
        for p in operating_points(truth, scores):
            pred = scores >= p["threshold"] / 100
            self.assertEqual(
                [p[k] for k in ["tn", "fp", "fn", "tp"]],
                confusion_matrix(truth, pred).ravel().tolist(),
            )
            self.assertAlmostEqual(p["f1"], f1_score(truth, pred), places=6)

    def test_no_positive_predictions(self):
        p = operating_points([0, 1], [0, 0.5])[100]
        self.assertIsNone(p["precision"])
        self.assertEqual(p["recall"], 0)

    def test_tie_uses_highest_threshold(self):
        self.assertEqual(select_cutoff([0, 1], [0.2, 0.7])["threshold"], 70)

    def test_perfect_interval(self):
        self.assertEqual(ap_interval([0, 1], [0, 1], samples=20), [1.0, 1.0])

    def test_snapshot_consistency(self):
        report = json.loads(REPORT.read_text())
        self.assertEqual(report["sha256"], data.DIGEST)
        self.assertEqual(
            report["winner"],
            max(report["models"], key=lambda k: report["models"][k]["cv_ap"]),
        )
        for model in report["models"].values():
            self.assertEqual(len(model["points"]), 101)
            previous = report["test"]
            for t, p in enumerate(model["points"]):
                self.assertEqual(p["threshold"], t)
                self.assertEqual(p["tp"] + p["fn"], report["positives"])
                self.assertEqual(
                    p["tn"] + p["fp"], report["test"] - report["positives"]
                )
                self.assertLessEqual(p["tp"] + p["fp"], previous)
                previous = p["tp"] + p["fp"]


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health(self):
        self.assertEqual(self.client.get("/api/health").json()["sample_size"], 294)

    def test_invalid_parameters(self):
        for query in [
            "model=unknown",
            "threshold=101",
            "threshold=-1",
            "threshold=4.5",
        ]:
            self.assertEqual(self.client.get("/api/metrics?" + query).status_code, 422)

    def test_zero_threshold(self):
        p = self.client.get("/api/metrics?model=forest&threshold=0").json()
        self.assertEqual(p["tp"] + p["fp"], 294)

    def test_default_cutoffs(self):
        for key in ["forest", "logistic"]:
            p = self.client.get("/api/metrics?model=" + key).json()
            self.assertEqual(p["threshold"], p["selected_threshold"])

    def test_static_report(self):
        self.assertEqual(
            self.client.get("/report.json").json(), json.loads(REPORT.read_text())
        )
        self.assertEqual(self.client.get("/data/ibm.csv").status_code, 404)
