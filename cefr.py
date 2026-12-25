"""Общий прогноз для обучения и двух режимов приложения."""

from pathlib import Path

import numpy as np
from scipy.sparse import hstack

LEVELS = ("A1", "A2", "B1", "B2", "C1", "C2")
MODEL_PATH = Path(__file__).resolve().parent / "models/local/cefr.joblib"


def predict_levels(classifiers, features):
    """Вернуть номера уровней от 1 до 6 и долю нарушений порядка порогов."""
    if len(classifiers) == 1:
        return classifiers[0].predict(features), None
    if len(classifiers) != len(LEVELS) - 1:
        raise ValueError("Неверное число классификаторов")
    probabilities = np.column_stack([
        classifier.predict_proba(features)[:, 1] for classifier in classifiers
    ])
    violations = (np.diff(probabilities, axis=1) > 0).any(axis=1)
    return 1 + (probabilities > 0.5).sum(axis=1), float(violations.mean())


def predict_bundle(bundle, sentences):
    """Use the same fitted model for one sentence or a sequence of sentences."""
    if bundle["config"]["family"] == "ridge":
        features = hstack([
            bundle["word_tfidf"].transform(sentences),
            bundle["char_tfidf"].transform(sentences),
        ], format="csr")
        cutoffs = bundle["cutoffs"]
        raw = bundle["regressor"].predict(features)
        return np.searchsorted(cutoffs, raw, side="right") + 1
    features = bundle["tfidf"].transform(sentences)
    return predict_levels(bundle["classifiers"], features)[0]
