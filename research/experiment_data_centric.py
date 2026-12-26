"""Сравнение весов классов, длины и порядковых функций потерь на dev."""

import itertools
import json

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, mean_absolute_error, recall_score
from threadpoolctl import threadpool_limits

from cefr import predict_levels
from scripts.train import ROOT, WORDS, load_data


def main():
    parts = load_data()
    train, dev = parts["train"], parts["dev"]
    y = train.level.to_numpy()
    truth = dev.level.to_numpy()
    word = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", min_df=2)
    char = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3,
                           max_features=150000, sublinear_tf=True)
    train_x = hstack([word.fit_transform(train.text), char.fit_transform(train.text)], format="csr")
    dev_x = hstack([word.transform(dev.text), char.transform(dev.text)], format="csr")
    lengths = np.array([len(WORDS.findall(text)) for text in train.text])
    dev_lengths = np.array([len(WORDS.findall(text)) for text in dev.text])
    # Квантили вычисляются исключительно на train и отдельно для каждого класса.
    unusual = np.zeros(len(train), dtype=bool)
    for level in range(1, 7):
        mask = y == level
        low, high = np.quantile(lengths[mask], [0.25, 0.75])
        unusual |= mask & ((lengths <= low) if level >= 5 else (lengths >= high) if level <= 3 else False)
    short_complex = (truth >= 5) & (dev_lengths <= 12)
    long_simple = (truth <= 3) & (dev_lengths >= 20)
    records = []
    with threadpool_limits(limits=1):
        for family, power, boost in itertools.product(("ordinal", "ridge"), (0.0, 0.5, 1.0), (1, 2)):
            weights = np.bincount(y)[y].astype(float) ** -power
            weights[unusual] *= boost
            weights /= weights.mean()
            if family == "ordinal":
                models = [
                    LogisticRegression(alpha=0.1, solver="lbfgs", max_iter=2000, tol=1e-4)
                    .fit(train_x, y > k, sample_weight=weights)
                    for k in range(1, 6)
                ]
                predicted, violations = predict_levels(models, dev_x)
            else:
                model = Ridge(alpha=1.0, solver="lsqr").fit(train_x, y, sample_weight=weights)
                predicted = np.clip(np.floor(model.predict(dev_x) + 0.5), 1, 6).astype(int)
                violations = None
            record = {
                "family": family, "class_weight_power": power, "unusual_length_boost": boost,
                "accuracy": float(accuracy_score(truth, predicted)),
                "mae": float(mean_absolute_error(truth, predicted)),
                "qwk": float(cohen_kappa_score(truth, predicted, labels=range(1, 7), weights="quadratic")),
                "macro_f1": float(f1_score(truth, predicted, labels=range(1, 7), average="macro", zero_division=0)),
                "recall": recall_score(truth, predicted, labels=range(1, 7), average=None, zero_division=0).tolist(),
                "short_c1_c2": {"n": int(short_complex.sum()), "mae": float(mean_absolute_error(truth[short_complex], predicted[short_complex]))},
                "long_a1_b1": {"n": int(long_simple.sum()), "mae": float(mean_absolute_error(truth[long_simple], predicted[long_simple]))},
                "threshold_violations": violations,
            }
            records.append(record)
            print(json.dumps(record), flush=True)
    out = ROOT / "runs/local/data-centric.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
