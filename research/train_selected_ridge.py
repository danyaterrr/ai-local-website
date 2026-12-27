"""Обучить ранее выбранный Ridge для приложения только на train CEFR-SP.

Подбора параметров и оценки на dev/test нет. Перед заменой models/local/cefr.joblib
сохраняется резервная копия прежней локальной модели.
"""

import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from cefr import MODEL_PATH, predict_bundle
from research.experiment_ridge_accuracy import CUTOFFS, REVISION, ROOT, SEED, fit_variant, load_part

SELECTED = "ridge_structure_1.7_5.3"
EXPECTED_CUTOFFS = [1.7, 2.5, 3.5, 4.5, 5.3]
SELECTION_REPORT = ROOT / "docs/results/ridge-accuracy.json"
OUTPUT_REPORT = ROOT / "runs/local/selected-ridge.json"


def same_fitted_model(left, right):
    """Распознать одинаковое обучение при различии байтов файлов joblib."""
    try:
        return (left["config"] == right["config"]
                and left["cutoffs"] == right["cutoffs"]
                and left["train_id_sha256"] == right["train_id_sha256"]
                and left["word"].vocabulary_ == right["word"].vocabulary_
                and left["char"].vocabulary_ == right["char"].vocabulary_
                and all(np.array_equal(left[key].idf_, right[key].idf_) for key in ("word", "char"))
                and all(np.array_equal(getattr(left["scaler"], key), getattr(right["scaler"], key))
                        for key in ("mean_", "scale_"))
                and np.array_equal(left["model"].coef_, right["model"].coef_)
                and np.array_equal(left["model"].intercept_, right["model"].intercept_))
    except (AttributeError, KeyError, TypeError):
        return False


def main():
    selection = json.loads(SELECTION_REPORT.read_text(encoding="utf-8"))
    if (selection["selected"] != SELECTED or selection["test_used"] is not False
            or selection["data_revision"] != REVISION
            or list(CUTOFFS[SELECTED]) != EXPECTED_CUTOFFS):
        raise SystemExit("Выбранная конфигурация не совпадает с зафиксированным исследованием.")
    train, train_hash = load_part("train")
    if train_hash != selection["train_id_sha256"]:
        raise SystemExit("Список обучающих ID не совпадает с исследованием.")
    with threadpool_limits(limits=1):
        bundle, _, training_seconds, _ = fit_variant(
            SELECTED, train.text, train.level.to_numpy(), None)
    model = bundle["model"]
    if (model.alpha != 1.0 or model.solver != "lsqr" or bundle["scaler"].n_features_in_ != 7
            or bundle["word"].ngram_range != (1, 2) or bundle["char"].ngram_range != (2, 5)):
        raise SystemExit("Обученная модель не соответствует зафиксированной конфигурации.")
    bundle.update({
        "config": {"family": "ridge_structure", "variant": SELECTED, "alpha": 1.0,
                   "class_weight_power": 0.5, "word_ngrams": [1, 2], "char_ngrams": [2, 5],
                   "structural_scale": 0.25, "seed": SEED},
        "cutoffs": EXPECTED_CUTOFFS,
        "data_revision": selection["data_revision"], "train_id_sha256": train_hash,
    })

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    sample = ["I waited.", "I missed the bus.", "I waited."]
    expected = predict_bundle(bundle, sample)
    with TemporaryDirectory(dir=MODEL_PATH.parent) as temporary:
        candidate = Path(temporary) / "cefr.joblib"
        joblib.dump(bundle, candidate, compress=3)
        restored = joblib.load(candidate)
        if restored["config"] != bundle["config"] or not np.array_equal(
            predict_bundle(restored, sample), expected
        ):
            raise SystemExit("Проверка сохранения и повторной загрузки модели не прошла.")
        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        backup = None
        reused_existing_file = False
        if MODEL_PATH.exists():
            previous_digest = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
            try:
                existing = joblib.load(MODEL_PATH)
            except Exception:
                existing = None
            if existing is not None and same_fitted_model(existing, bundle):
                digest = previous_digest
                reused_existing_file = True
            elif previous_digest != digest:
                backup = MODEL_PATH.with_name(f"cefr-before-selected-{previous_digest[:12]}.joblib")
                if not backup.exists():
                    shutil.copy2(MODEL_PATH, backup)
        if not reused_existing_file:
            candidate.replace(MODEL_PATH)

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0], "variant": SELECTED,
        "config": bundle["config"], "cutoffs": EXPECTED_CUTOFFS,
        "data_revision": bundle["data_revision"], "train_id_sha256": train_hash,
        "train_size": len(train), "train_seconds": training_seconds,
        "model_sha256": digest, "backup": backup.name if backup else None,
        "reused_existing_file": reused_existing_file,
        "selection_report": str(SELECTION_REPORT.relative_to(ROOT)), "test_used": False,
        "dev_used": False,
        "versions": {name: version(name) for name in
                     ("scikit-learn", "numpy", "scipy", "pandas", "joblib", "threadpoolctl")},
    }
    OUTPUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
