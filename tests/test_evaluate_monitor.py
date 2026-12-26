"""Checks for quality metrics and repeated-run monitoring, without corpus access."""

import unittest

import numpy as np

from scripts.evaluate import metrics, monitor


class QualityMonitorTests(unittest.TestCase):
    def test_per_level_counts_precision_recall_and_distance(self):
        result = metrics(np.array([1, 1, 2, 2]), np.array([1, 2, 2, 3]))
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["mae"], 0.5)
        self.assertEqual(result["by_level"]["A1"], {
            "n": 2, "predicted_n": 1, "precision": 1.0,
            "recall": 0.5, "f1": 2 / 3, "mae": 0.5,
        })
        self.assertEqual(result["by_level"]["A2"]["precision"], 0.5)
        self.assertEqual(result["by_level"]["A2"]["recall"], 0.5)
        self.assertEqual(metrics(np.array([1, 1]), np.array([1, 3]))["large_error_n"], 1)

    def test_recall_drop_requests_review_and_mismatched_data_is_rejected(self):
        before = metrics(np.array([1, 2, 3]), np.array([1, 2, 2]))
        after = metrics(np.array([1, 2, 3]), np.array([2, 2, 3]))
        common = {"split": "dev", "selected": "ridge_structure_1.7_5.3",
                  "id_sha256": "same", "model_sha256": "model", "metrics": {"all": {}}}
        previous = {**common, "metrics": {"all": {common["selected"]: before}}}
        current = {**common, "metrics": {"all": {common["selected"]: after}}}
        result = monitor(current, previous)
        self.assertTrue(result["review_needed"])
        self.assertLess(result["recall_delta"]["A1"], 0)
        with self.assertRaises(SystemExit):
            monitor(current, {**previous, "id_sha256": "different"})


if __name__ == "__main__":
    unittest.main()
