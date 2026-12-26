"""Подбор порогов для крайних уровней с отложенной частью dev."""

import itertools
import json

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, recall_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from scripts.train import ROOT, load_data


def decode(probabilities, low, high):
    levels = 1 + (probabilities > 0.5).sum(axis=1)
    levels[probabilities[:, 0] <= low] = 1
    levels[probabilities[:, 4] > high] = 6
    return levels


def summary(truth, predicted):
    recall = recall_score(truth, predicted, labels=range(1, 7), average=None, zero_division=0)
    return {
        "n": len(truth), "accuracy": accuracy_score(truth, predicted),
        "mae": mean_absolute_error(truth, predicted),
        "macro_f1": f1_score(truth, predicted, labels=range(1, 7), average="macro", zero_division=0),
        "recall": recall.tolist(),
        "correct_a1": int(((truth == 1) & (predicted == 1)).sum()),
        "total_a1": int((truth == 1).sum()),
        "correct_c2": int(((truth == 6) & (predicted == 6)).sum()),
        "total_c2": int((truth == 6).sum()),
    }


def main():
    parts = load_data()
    train, dev = parts["train"], parts["dev"]
    y = train.level.to_numpy()
    truth = dev.level.to_numpy()
    calibration, validation = train_test_split(
        np.arange(len(dev)), test_size=0.5, random_state=42, stratify=truth
    )
    word = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", min_df=2)
    char = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3,
                           max_features=150000, sublinear_tf=True)
    train_features = hstack([word.fit_transform(train.text), char.fit_transform(train.text)], format="csr")
    dev_features = hstack([word.transform(dev.text), char.transform(dev.text)], format="csr")
    weights = 1 / np.sqrt(np.bincount(y)[y])
    weights /= weights.mean()
    with threadpool_limits(limits=1):
        models = [
            LogisticRegression(alpha=0.1, solver="lbfgs", max_iter=2000, tol=1e-4)
            .fit(train_features, y > k, sample_weight=weights)
            for k in range(1, 6)
        ]
        probabilities = np.column_stack([m.predict_proba(dev_features)[:, 1] for m in models])

    candidates = []
    for low, high in itertools.product(np.arange(0.025, 0.976, 0.025), repeat=2):
        if high > low:
            continue
        pred = decode(probabilities[calibration], low, high)
        result = summary(truth[calibration], pred)
        if result["mae"] <= 0.80:
            candidates.append((result["recall"][0] + result["recall"][5],
                               -result["mae"], -low, -high, low, high))
    if not candidates:
        raise SystemExit("Нет порогов, удовлетворяющих ограничению MAE на настройке.")
    _, _, _, _, low, high = max(candidates)
    report = {
        "seed": 42, "calibration_size": len(calibration), "validation_size": len(validation),
        "threshold_a1": float(low), "threshold_c2": float(high),
        "validation_fixed_thresholds": summary(truth[validation], decode(probabilities[validation], 0.5, 0.5)),
        "validation_tuned_thresholds": summary(truth[validation], decode(probabilities[validation], low, high)),
    }
    out = ROOT / "runs/local/extremes"
    out.mkdir(parents=True, exist_ok=True)
    dev.iloc[calibration][["id"]].to_csv(out / "calibration_ids.csv", index=False)
    dev.iloc[validation][["id"]].to_csv(out / "validation_ids.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
