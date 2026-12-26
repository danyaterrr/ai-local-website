"""Общий прогноз для обучения и двух режимов приложения."""

from pathlib import Path
import re

import numpy as np
from scipy.sparse import hstack

LEVELS = ("A1", "A2", "B1", "B2", "C1", "C2")
MODEL_PATH = Path(__file__).resolve().parent / "models/local/cefr.joblib"
JOINT_PATH = MODEL_PATH.with_name("joint.joblib")
STRUCTURE_WORDS = re.compile(r"\w+", re.UNICODE)


def structural_features(sentences):
    """Seven features used by the frozen ridge_structure_1.7_5.3 experiment."""
    values = []
    for sentence in sentences:
        words = STRUCTURE_WORDS.findall(sentence)
        count = len(words)
        values.append([np.log1p(count), sum(map(len, words)) / max(count, 1),
                       len({word.casefold() for word in words}) / max(count, 1),
                       sentence.count(","), sentence.count(";"), sentence.count(":"),
                       sum(char.isdigit() for char in sentence)])
    return np.asarray(values, dtype=float).reshape(-1, 7)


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
    family = bundle["config"]["family"]
    if family == "joint":
        from joint_features import predict
        return predict(bundle, sentences)
    if family == "ridge_structure":
        features = hstack([
            bundle["word"].transform(sentences),
            bundle["char"].transform(sentences),
            0.25 * bundle["scaler"].transform(structural_features(sentences)),
        ], format="csr")
        raw = bundle["model"].predict(features)
        return np.searchsorted(bundle["cutoffs"], raw, side="right") + 1
    if family == "ridge":
        features = hstack([
            bundle["word_tfidf"].transform(sentences),
            bundle["char_tfidf"].transform(sentences),
        ], format="csr")
        cutoffs = bundle["cutoffs"]
        raw = bundle["regressor"].predict(features)
        return np.searchsorted(cutoffs, raw, side="right") + 1
    features = bundle["tfidf"].transform(sentences)
    return predict_levels(bundle["classifiers"], features)[0]
