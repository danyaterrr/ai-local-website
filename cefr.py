"""Общий прогноз для обучения и двух режимов приложения."""

from pathlib import Path

import numpy as np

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
