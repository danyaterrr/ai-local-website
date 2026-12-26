"""Локальный эксперимент на дополнительном корпусе A1–A2."""

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import radius_neighbors_graph
from threadpoolctl import threadpool_limits

from cefr import MODEL_PATH, predict_levels
from scripts.train import load_data, score

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data/private/bostanci-a1-a2/CEFRLevel_clean.csv"
DIGEST = "e6ed4f42d134e630868be90a17d949cb71349bc63960d7906342de1c2294d2fc"


def normalize(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def main():
    if hashlib.sha256(CORPUS.read_bytes()).hexdigest() != DIGEST:
        raise SystemExit("Контрольная сумма дополнительного корпуса не совпадает.")
    extra = pd.read_csv(CORPUS)
    if extra.isna().any().any() or set(extra.label) != {"A1", "A2"}:
        raise SystemExit("Неожиданный формат дополнительного корпуса.")
    base = load_data(include_test=True)
    known = set(normalize(s) for part in base.values() for s in part.text)
    extra["id"] = np.arange(2, len(extra) + 2)
    extra = extra[~extra.text.map(normalize).isin(known)].reset_index(drop=True)
    char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5))
    features = char.fit_transform(extra.text)
    graph = radius_neighbors_graph(
        features, radius=0.15, metric="cosine", mode="connectivity", n_jobs=1
    )
    _, groups = connected_components(graph, directed=False)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, holdout_idx = next(splitter.split(extra, extra.label, groups))
    train_extra = extra.iloc[train_idx]
    holdout = extra.iloc[holdout_idx]
    if set(groups[train_idx]) & set(groups[holdout_idx]):
        raise RuntimeError("Группы пересекаются.")

    text = pd.concat([base["train"].text, train_extra.text], ignore_index=True)
    labels = np.concatenate([base["train"].level.to_numpy(), train_extra.label.map({"A1": 1, "A2": 2})])
    tfidf = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", min_df=2)
    x = tfidf.fit_transform(text)
    validation = tfidf.transform(base["dev"].text)
    truth = holdout.label.map({"A1": 1, "A2": 2}).to_numpy()
    with threadpool_limits(limits=1):
        models = [
            LogisticRegression(alpha=1, solver="lbfgs", max_iter=2000, tol=1e-4).fit(x, labels > k)
            for k in range(1, 6)
        ]
        candidate, _ = predict_levels(models, tfidf.transform(holdout.text))
        dev_prediction, _ = predict_levels(models, validation)
        original = joblib.load(MODEL_PATH)
        baseline, _ = predict_levels(original["classifiers"], original["tfidf"].transform(holdout.text))
    results = {}
    for name, predicted in (("current", baseline), ("candidate", candidate)):
        results[name] = {
            "accuracy": float(accuracy_score(truth, predicted)),
            "mae": float(mean_absolute_error(truth, predicted)),
            "recall": recall_score(truth, predicted, labels=[1, 2], average=None, zero_division=0).tolist(),
            "prediction_counts": {str(k): int(np.sum(predicted == k)) for k in range(1, 7)},
        }
    results["candidate"]["cefr_sp_dev_mae"] = score(base["dev"].level.to_numpy(), dev_prediction)[0] / len(base["dev"])
    report = {
        "sha256": DIGEST, "grouping": "character tf-idf 3–5 cosine >= 0.85, connected components",
        "seed": 42, "rows_excluded": 9167 - len(extra),
        "train": len(train_idx), "holdout": len(holdout_idx),
        "holdout_counts": holdout.label.value_counts().to_dict(), "results": results,
    }
    out = ROOT / "runs/local/a1a2"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": extra.id, "group": groups, "split": np.where(
        np.isin(np.arange(len(extra)), holdout_idx), "holdout", "train"
    )}).to_csv(out / "split.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
