"""Build the exploratory Ridge CEFR model; --activate switches the local app to it.

Thresholds are chosen on train-only out-of-fold predictions. The test split is
not read. This does not constitute a new independent final evaluation.
"""

import argparse
import hashlib
import json
import shutil
from importlib.metadata import version

import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from cefr import MODEL_PATH, predict_bundle
from research.experiment_ridge_boundaries import choose_boundaries, features, fit_predict, fit_ridge, metrics
from scripts.train import ID_HASH, REVISION, ROOT, load_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activate", action="store_true", help="Use this candidate in the local app")
    args = parser.parse_args()
    parts = load_data()
    train, dev = parts["train"], parts["dev"]
    y = train.level.to_numpy()
    truth = dev.level.to_numpy()
    out_of_fold = np.empty(len(train))
    with threadpool_limits(limits=1):
        splitter = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
        for fit, valid in splitter.split(train.text, y):
            out_of_fold[valid] = fit_predict(train.text.iloc[fit], y[fit], train.text.iloc[valid])
        low, high, original_oof, calibrated_oof = choose_boundaries(out_of_fold, y)
        word, char, x, _ = features(train.text, dev.text)
        regressor = fit_ridge(x, y)

    bundle = {
        "config": {"family": "ridge", "alpha": 1.0, "class_weight_power": 0.5,
                   "word_ngrams": [1, 2], "char_ngrams": [2, 5], "thresholds": "train OOF"},
        "word_tfidf": word, "char_tfidf": char, "regressor": regressor,
        "cutoffs": [low, 2.5, 3.5, 4.5, high],
        "data_revision": REVISION, "id_sha256": ID_HASH,
    }
    prediction = predict_bundle(bundle, dev.text.tolist())
    report = {
        "candidate": "Ridge word+char TF-IDF with train-OOF edge calibration",
        "train_size": len(train), "dev_size": len(dev), "test_used": False,
        "cutoffs": bundle["cutoffs"],
        "train_oof": {"original": original_oof, "calibrated": calibrated_oof},
        "dev": metrics(truth, prediction),
        "versions": {name: version(name) for name in ("scikit-learn", "numpy", "scipy", "joblib")},
        "data_revision": REVISION, "id_sha256": ID_HASH,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    candidate = MODEL_PATH.with_name("cefr-ridge.joblib")
    joblib.dump(bundle, candidate, compress=3)
    report["candidate_sha256"] = hashlib.sha256(candidate.read_bytes()).hexdigest()
    output = ROOT / "runs/local/ridge-candidate.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.activate:
        backup = MODEL_PATH.with_name("cefr-before-ridge.joblib")
        if MODEL_PATH.exists() and joblib.load(MODEL_PATH)["config"]["family"] != "ridge":
            shutil.copy2(MODEL_PATH, backup)
        shutil.copy2(candidate, MODEL_PATH)
        report["activated"] = True
    else:
        report["activated"] = False
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
