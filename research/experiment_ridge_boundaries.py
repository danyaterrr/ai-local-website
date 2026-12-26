"""Calibrate the A1/C2 boundaries on train-only out-of-fold predictions.

This is an exploratory candidate. The original CEFR-SP test split is never read.
"""

import json
from importlib.metadata import version

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, mean_absolute_error, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from scripts.train import ROOT, load_data


def features(train_text, other_text):
    word = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", min_df=2)
    char = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3,
                           max_features=150000, sublinear_tf=True)
    x = hstack([word.fit_transform(train_text), char.fit_transform(train_text)], format="csr")
    other = hstack([word.transform(other_text), char.transform(other_text)], format="csr")
    return word, char, x, other


def fit_ridge(x, y):
    weights = np.bincount(y)[y].astype(float) ** -0.5
    weights /= weights.mean()
    return Ridge(alpha=1.0, solver="lsqr").fit(x, y, sample_weight=weights)


def fit_predict(train_text, y, other_text):
    _, _, x, other = features(train_text, other_text)
    return fit_ridge(x, y).predict(other)


def decode(raw, low=1.5, high=5.5):
    # Keep the four middle cutoffs fixed; change only the two edge decisions.
    return np.searchsorted([low, 2.5, 3.5, 4.5, high], raw, side="right") + 1


def metrics(y, prediction):
    recall = recall_score(y, prediction, labels=range(1, 7), average=None, zero_division=0)
    precision = precision_score(y, prediction, labels=range(1, 7), average=None, zero_division=0)
    per_class_f1 = f1_score(y, prediction, labels=range(1, 7), average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "mae": float(mean_absolute_error(y, prediction)),
        "qwk": float(cohen_kappa_score(y, prediction, labels=range(1, 7), weights="quadratic")),
        "macro_f1": float(f1_score(y, prediction, labels=range(1, 7), average="macro", zero_division=0)),
        "recall": recall.tolist(),
        "precision": precision.tolist(),
        "per_class_f1": per_class_f1.tolist(),
        "errors_2_or_more": int((np.abs(y - prediction) >= 2).sum()),
        "a1_correct": int(((y == 1) & (prediction == 1)).sum()),
        "a1_total": int((y == 1).sum()),
        "c2_correct": int(((y == 6) & (prediction == 6)).sum()),
        "c2_total": int((y == 6).sum()),
    }


def choose_boundaries(raw, y):
    baseline = metrics(y, decode(raw))
    candidates = []
    for low in np.round(np.arange(1.5, 2.301, 0.05), 2):
        for high in np.round(np.arange(4.7, 5.501, 0.05), 2):
            result = metrics(y, decode(raw, low, high))
            # The extra edge recall cannot cost more than these train-OOF tolerances.
            if (result["mae"] > baseline["mae"] + 0.02
                    or result["accuracy"] < baseline["accuracy"] - 0.02
                    or result["qwk"] < baseline["qwk"] - 0.01
                    or result["macro_f1"] < baseline["macro_f1"] - 0.02
                    or min(result["precision"][0], result["precision"][5]) < 0.25):
                continue
            edge_recall = min(result["recall"][0], result["recall"][5])
            candidates.append((edge_recall, result["recall"][0] + result["recall"][5],
                               result["macro_f1"], -result["mae"], -low, high, low))
    *_, high, low = max(candidates)
    return float(low), float(high), baseline, metrics(y, decode(raw, low, high))


def main():
    parts = load_data()
    train, dev = parts["train"], parts["dev"]
    y = train.level.to_numpy()
    truth = dev.level.to_numpy()
    out_of_fold = np.empty(len(train))
    splitter = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    with threadpool_limits(limits=1):
        for fold, (fit, valid) in enumerate(splitter.split(train.text, y), 1):
            out_of_fold[valid] = fit_predict(train.text.iloc[fit], y[fit], train.text.iloc[valid])
            print(f"Train-only fold {fold}/4", flush=True)
        low, high, oof_original, oof_calibrated = choose_boundaries(out_of_fold, y)
        dev_raw = fit_predict(train.text, y, dev.text)

    report = {
        "split": "CEFR-SP dev; threshold search uses train-only OOF",
        "train": len(train), "dev": len(dev), "folds": 4, "seed": 42,
        "model": "word+char TF-IDF, Ridge alpha=1, inverse-sqrt class frequency weights",
        "boundary_search": {"low": [1.5, 2.3, 0.05], "high": [4.7, 5.5, 0.05],
                            "max_mae_increase": 0.02, "max_accuracy_drop": 0.02,
                            "max_qwk_drop": 0.01, "max_macro_f1_drop": 0.02,
                            "min_edge_precision": 0.25},
        "chosen_boundaries": {"A1_A2": low, "C1_C2": high},
        "train_oof": {"original": oof_original, "calibrated": oof_calibrated},
        "dev": {"original": metrics(truth, decode(dev_raw)),
                "calibrated": metrics(truth, decode(dev_raw, low, high))},
        "versions": {name: version(name) for name in ("scikit-learn", "numpy", "scipy")},
    }
    target = ROOT / "runs/local/ridge-boundaries.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
