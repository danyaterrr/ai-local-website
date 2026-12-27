"""Не допускать неверных выводов при парном сравнении контрольных отчётов."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from research.compare_joint_reports import compare


class CompareJointReportsTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.old = Path(self.folder.name) / "old.csv"
        self.new = Path(self.folder.name) / "new.csv"
        self.rows = pd.DataFrame({
            "id": [f"SP-{i}" for i in range(6)] + [f"RM-{i}" for i in range(6)],
            "corpus": ["SP"] * 6 + ["RM"] * 6,
            "level": list(range(1, 7)) * 2,
            "prediction": list(range(1, 7)) * 2,
        })

    def test_quality_decline_is_flagged_for_each_corpus(self):
        self.rows.to_csv(self.old, index=False)
        changed = self.rows.copy()
        changed.loc[0, "prediction"] = 3
        changed.loc[11, "prediction"] = 4
        changed.sample(frac=1, random_state=7).to_csv(self.new, index=False)
        result = compare(self.old, self.new, "prediction", "prediction")
        self.assertTrue(result["review_needed"])
        self.assertEqual(result["corpora"]["SP"]["delta"]["large_error_n"], 1)
        self.assertLess(result["corpora"]["SP"]["recall"]["A1"]["delta"], 0)
        self.assertLess(result["corpora"]["RM"]["recall"]["C2"]["delta"], 0)

    def test_control_id_and_label_mismatch_rejected(self):
        self.rows.to_csv(self.old, index=False)
        changed = self.rows.copy()
        changed.loc[0, "id"] = "different"
        changed.to_csv(self.new, index=False)
        with self.assertRaisesRegex(ValueError, "Control IDs differ"):
            compare(self.old, self.new, "prediction", "prediction")
        changed = self.rows.copy()
        changed.loc[0, "level"] = 2
        changed.to_csv(self.new, index=False)
        with self.assertRaisesRegex(ValueError, "Control labels or corpora differ"):
            compare(self.old, self.new, "prediction", "prediction")

    def test_empty_and_whitespace_ids_rejected_in_either_report(self):
        for path in (self.old, self.new):
            for value in ("", " ", " \t "):
                with self.subTest(path=path.name, id=value):
                    self.rows.to_csv(self.old, index=False)
                    self.rows.to_csv(self.new, index=False)
                    changed = self.rows.copy()
                    changed.loc[0, "id"] = value
                    changed.to_csv(path, index=False)
                    with self.assertRaisesRegex(ValueError, "empty or duplicate IDs"):
                        compare(self.old, self.new, "prediction", "prediction")

    def test_corpus_mismatch_rejected_with_matching_ids_and_labels(self):
        self.rows.to_csv(self.old, index=False)
        changed = self.rows.copy()
        changed.loc[0, "corpus"] = "RM"
        changed.to_csv(self.new, index=False)
        with self.assertRaisesRegex(ValueError, "Control labels or corpora differ"):
            compare(self.old, self.new, "prediction", "prediction")

    def test_missing_extreme_level_recall_requires_review(self):
        for row, corpus, missing_level, other_corpus in (
            (0, "SP", "A1", "RM"),
            (11, "RM", "C2", "SP"),
        ):
            with self.subTest(corpus=corpus, level=missing_level):
                rows = self.rows.drop(index=row)
                rows.to_csv(self.old, index=False)
                rows.to_csv(self.new, index=False)
                result = compare(self.old, self.new, "prediction", "prediction")
                missing = result["corpora"][corpus]["recall"][missing_level]
                self.assertEqual(missing, {
                    "available": False, "n": 0,
                    "old": None, "new": None, "delta": None,
                })
                self.assertTrue(result["corpora"][corpus]["review_needed"])
                self.assertFalse(result["corpora"][other_corpus]["review_needed"])
                self.assertTrue(result["review_needed"])
