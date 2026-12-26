"""Recheck the public aggregates and feature order without private data."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from scripts.evaluate import metrics
from joint_features import fit_features, transform
from scripts.train import ROOT


class JointProtocolTests(unittest.TestCase):
    def test_feature_order(self):
        sentences = ["We went home.", "We went there.", "We went home!", "I waited ."]
        order = [3, 0, 3, 2]
        # Exercise the full numeric block even without the optional wordfreq package.
        with patch("joint_features.frequency", side_effect=lambda word: float(len(word))):
            bundle, train = fit_features(sentences, "style")
            actual = transform(bundle, [sentences[i] for i in order])
        np.testing.assert_allclose(actual.toarray(), train[order].toarray(), atol=1e-12)

    def test_published_metrics(self):
        path = ROOT / "docs/results/joint-cefr.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertFalse(report["holdout"]["independent"])
        self.assertEqual(report["cv"]["selected"], report["holdout"]["model"]["config"]["variant"])
        for scores in (report["cv"]["by_genre_and_level"], report["holdout"]["scores"]):
            for name, sources in scores.items():
                for source, stored in sources.items():
                    with self.subTest(model=name, source=source):
                        counts = np.asarray(stored["matrix"]).ravel()
                        pairs = np.indices((6, 6)).reshape(2, -1) + 1
                        truth, predicted = np.repeat(pairs, counts, axis=1)
                        computed = metrics(truth, predicted)
                        computed["bias"] = float(np.mean(predicted - truth))
                        for key, value in computed.items():
                            if isinstance(value, float):
                                self.assertAlmostEqual(value, stored[key])
                            else:
                                self.assertEqual(value, stored[key])
