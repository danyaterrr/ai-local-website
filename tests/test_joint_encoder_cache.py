"""Validate the MiniLM cache without downloading weights or using private data."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.joint_data import digest_ids
from joint_encoder import REVISION, load_cache, save_cache, vector_digest, verify_against_encoder
from scripts.train_joint import embeddings, ensure_cv_cache


class MiniLMCacheTests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "normalized-encoder.npz"
        self.frame = pd.DataFrame({"id": [f"example-{i}" for i in range(12)],
                                   "text": [f"Example sentence {i}." for i in range(12)]})
        self.vectors = np.zeros((12, 384), dtype=np.float32)
        self.vectors[:, 0] = 1
        save_cache(self.path, self.frame, self.vectors)

    def test_valid_cache_is_reused(self):
        with patch("scripts.train_joint.OUT", self.path.parent):
            np.testing.assert_array_equal(embeddings(self.frame), self.vectors)

    def test_changed_vector_after_first_eight_is_rejected(self):
        with np.load(self.path) as cached:
            fields = {name: cached[name] for name in cached.files}
        fields["x"][10, 0] = 0
        np.savez(self.path, **fields)
        with patch("scripts.train_joint.OUT", self.path.parent):
            with self.assertRaisesRegex(ValueError, "vector checksum mismatch"):
                embeddings(self.frame)

    def test_changed_text_with_same_ids_is_rejected(self):
        changed = self.frame.copy()
        changed.loc[10, "text"] = "Different sentence."
        with self.assertRaisesRegex(ValueError, "input data or encoder version mismatch"):
            load_cache(self.path, changed)

    def test_changed_encoder_revision_is_rejected(self):
        with np.load(self.path) as cached:
            fields = {name: cached[name] for name in cached.files}
        fields["revision"] = "different-revision"
        np.savez(self.path, **fields)
        with self.assertRaisesRegex(ValueError, "input data or encoder version mismatch"):
            load_cache(self.path, self.frame)

    def test_old_cache_requires_regeneration(self):
        np.savez(self.path, ids=digest_ids(self.frame), revision=REVISION, x=self.vectors)
        with self.assertRaisesRegex(ValueError, "old or incomplete cache format.*python joint_encoder.py"):
            load_cache(self.path, self.frame)

    def test_cv_report_is_bound_to_cache_vectors(self):
        ensure_cv_cache({"encoder_cache_sha256": vector_digest(self.vectors)}, self.vectors)
        changed = self.vectors.copy()
        changed[10, 0] = 0
        with self.assertRaisesRegex(ValueError, "rerun `python -m scripts.train_joint cv`"):
            ensure_cv_cache({"encoder_cache_sha256": vector_digest(self.vectors)}, changed)

    def test_packed_encoder_must_match_all_rows(self):
        with patch("joint_encoder.restore", return_value=object()), \
                patch("joint_encoder.encode", return_value=self.vectors.copy()):
            verify_against_encoder(self.frame, self.vectors, {"weights": b"test"})
        changed = self.vectors.copy()
        changed[10, 0] = 0
        with patch("joint_encoder.restore", return_value=object()), \
                patch("joint_encoder.encode", return_value=changed):
            with self.assertRaisesRegex(ValueError, "differs from the packed encoder"):
                verify_against_encoder(self.frame, self.vectors, {"weights": b"test"})


if __name__ == "__main__":
    unittest.main()
