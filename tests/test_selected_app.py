"""Сохранять воспроизводимость исторического Ridge для сравнений."""

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

from cefr import MODEL_PATH, predict_bundle


class SelectedModelIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not MODEL_PATH.is_file():
            raise unittest.SkipTest("Run train_selected_ridge.py first")
        cls.bundle = joblib.load(MODEL_PATH)
        if cls.bundle.get("config", {}).get("variant") != "ridge_structure_1.7_5.3":
            raise unittest.SkipTest("Run train_selected_ridge.py first")

    def test_roundtrip_and_repeated_prediction(self):
        sentences = ["I waited.", "I missed the bus.", "I waited."]
        expected = predict_bundle(self.bundle, sentences)
        self.assertEqual(expected[0], expected[2])
        self.assertEqual(expected[0], predict_bundle(self.bundle, sentences[:1])[0])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "copy.joblib"
            joblib.dump(self.bundle, path, compress=3)
            actual = predict_bundle(joblib.load(path), sentences)
        np.testing.assert_array_equal(expected, actual)


if __name__ == "__main__":
    unittest.main()
