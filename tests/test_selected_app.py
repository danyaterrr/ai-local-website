"""Smoke checks for the trained local candidate and both UI modes."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
from lingua import Language

import app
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

    def test_sentence_text_and_summary(self):
        with patch.object(app, "language_evidence", return_value=(Language.ENGLISH, 1.0)):
            single = app.assess("I waited.", app.SENTENCE)
            text = app.assess("I waited. I missed the bus. I waited.", app.TEXT)
        self.assertEqual(single[1:], (None, False))
        self.assertEqual(text[1:], (None, False))
        self.assertEqual([sentence for sentence, _ in text[0]],
                         ["I waited.", "I missed the bus.", "I waited."])
        self.assertEqual(text[0][0][1], single[0][0][1])
        self.assertEqual(text[0][0][1], text[0][2][1])
        with (patch.object(app.st, "subheader"), patch.object(app.st, "dataframe"),
              patch.object(app.st, "bar_chart") as chart, patch.object(app.st, "write"),
              patch.object(app.st, "caption")):
            app.show_results(text[0])
        self.assertEqual(int(chart.call_args.args[0].sum()), 3)

    def test_invalid_input_never_loads_model(self):
        cases = (("   ", app.SENTENCE),
                 ("Я вчера оставил тетрадь в автобусе", app.SENTENCE),
                 ("I missed the bus. I walked home.", app.SENTENCE),
                 ("I waited.", app.TEXT))
        with patch.object(app, "load_model") as loader:
            for sentence, mode in cases:
                rows, hint, _ = app.assess(sentence, mode)
                self.assertEqual(rows, [])
                self.assertIsNotNone(hint)
        loader.assert_not_called()

    def test_model_failure_hides_partial_results(self):
        with (patch.object(app, "language_evidence", return_value=(Language.ENGLISH, 1.0)),
              patch.object(app, "predict_bundle", return_value=[2])):
            rows, hint, confirm = app.assess("I missed the bus. I walked home.", app.TEXT)
        self.assertEqual(rows, [])
        self.assertEqual(hint, app.MODEL_ERROR)
        self.assertFalse(confirm)

    def test_missing_model_hides_results(self):
        with (tempfile.TemporaryDirectory() as temporary,
              patch.object(app, "language_evidence", return_value=(Language.ENGLISH, 1.0)),
              patch.object(app, "MODEL_PATH", Path(temporary) / "missing.joblib")):
            rows, hint, confirm = app.assess("I waited.", app.SENTENCE)
        self.assertEqual(rows, [])
        self.assertEqual(hint, app.MODEL_ERROR)
        self.assertFalse(confirm)


if __name__ == "__main__":
    unittest.main()
