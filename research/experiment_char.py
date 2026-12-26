"""Исследовательское сравнение словных и символьных признаков на dev."""

import itertools
import json

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, recall_score
from threadpoolctl import threadpool_limits

from cefr import predict_levels
from scripts.train import ROOT, load_data


def main():
    parts = load_data()
    train, dev = parts["train"], parts["dev"]
    labels = train.level.to_numpy()
    truth = dev.level.to_numpy()
    word = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", min_df=2)
    char = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3,
                           max_features=150000, sublinear_tf=True)
    word_train, char_train = word.fit_transform(train.text), char.fit_transform(train.text)
    word_dev, char_dev = word.transform(dev.text), char.transform(dev.text)
    records = []
    with threadpool_limits(limits=1):
        for char_weight, power, alpha in itertools.product((0.5, 1.0), (0.5, 1.0, 1.5), (1, 0.1)):
            features = hstack([word_train, char_train * char_weight], format="csr")
            validation = hstack([word_dev, char_dev * char_weight], format="csr")
            weights = 1 / np.bincount(labels)[labels] ** power
            weights /= weights.mean()
            classifiers = [
                LogisticRegression(alpha=alpha, solver="lbfgs", max_iter=2000, tol=1e-4)
                .fit(features, labels > k, sample_weight=weights)
                for k in range(1, 6)
            ]
            prediction, violations = predict_levels(classifiers, validation)
            result = {
                "char_weight": char_weight, "power": power, "alpha": alpha,
                "accuracy": accuracy_score(truth, prediction),
                "mae": mean_absolute_error(truth, prediction),
                "macro_f1": f1_score(truth, prediction, labels=range(1, 7),
                                     average="macro", zero_division=0),
                "recall": recall_score(truth, prediction, labels=range(1, 7),
                                       average=None, zero_division=0).tolist(),
                "violations": violations,
            }
            records.append(result)
            print(json.dumps(result), flush=True)
    path = ROOT / "runs/local/char-experiment.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
