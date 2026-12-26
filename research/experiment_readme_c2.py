"""Исследовательское сравнение на 27 предложениях ReadMe++ с меткой C2."""

import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from cefr import MODEL_PATH, predict_levels
from scripts.train import ROOT, load_data


def normalize(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def main():
    parts = load_data(include_test=True)
    known = {normalize(text) for part in parts.values() for text in part.text}
    rows = []
    folder = ROOT / "data/private/readmepp/dataset/en"
    for path in sorted(folder.glob("*.xlsx")):
        frame = pd.read_excel(path)
        for index, row in frame.iterrows():
            allowed = row.Domain == "Wikipedia" or (
                row.Domain == "Finance" and row["Sub-domain"] == "Finance"
            )
            if row.Rating == 6 and allowed and normalize(row.Sentence) not in known:
                rows.append((path.name, int(index) + 2, row.Domain, row.Sentence))
    if len(rows) != 27:
        raise SystemExit("Ожидалось 27 кандидатов C2. Проверьте ревизию и состав корпуса.")

    train = parts["train"]
    labels = train.level.to_numpy()
    word = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", min_df=2)
    char = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3,
                           max_features=150000, sublinear_tf=True)
    features = hstack([word.fit_transform(train.text), char.fit_transform(train.text)], format="csr")
    sentences = [row[3] for row in rows]
    validation = hstack([word.transform(sentences), char.transform(sentences)], format="csr")
    weights = 1 / np.sqrt(np.bincount(labels)[labels])
    weights /= weights.mean()
    with threadpool_limits(limits=1):
        models = [
            LogisticRegression(alpha=0.1, solver="lbfgs", max_iter=2000, tol=1e-4)
            .fit(features, labels > k, sample_weight=weights)
            for k in range(1, 6)
        ]
        candidate, _ = predict_levels(models, validation)
        original = joblib.load(MODEL_PATH)
        baseline, _ = predict_levels(original["classifiers"], original["tfidf"].transform(sentences))
    output = ROOT / "runs/local/readme_c2"
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"file": row[0], "row": row[1], "source": row[2],
         "current": int(old), "candidate": int(new)}
        for row, old, new in zip(rows, baseline, candidate)
    ]).to_csv(output / "predictions.csv", index=False)
    print(f"C2: текущая модель {sum(baseline == 6)}/27, кандидат {sum(candidate == 6)}/27")


if __name__ == "__main__":
    main()
