"""Подготовить локальную модель. Контрольная часть участвует только в сверке ID."""

import hashlib
import itertools
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from cefr import LEVELS, MODEL_PATH, predict_levels

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data/private/cefr-sp"
REVISION = "2ba4a5005fbff68ab0f863891cf977c50fdcda29"
ID_HASH = "61edeeb0d0e4948d0b256df5e196b5d47d763a51eeafff77a5c1eacbd85cedd6"
EXCLUSIONS = {
    "SCoRE/train": {660, 787},
    "SCoRE/dev": {375},
    "SCoRE/test": {145},
    "Wiki-Auto/train": {916, 1467, 1468, 593, 1135, 2720, 3651, 3652, 5226, 5227, 1907},
    "Wiki-Auto/dev": {327},
    "Wiki-Auto/test": {2, 443, 10, 23},
}
WORDS = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*")


def load_data(*, include_test=False):
    if not CORPUS.is_dir():
        raise SystemExit("Сначала загрузите CEFR-SP в data/private/cefr-sp по протоколу docs/JOINT_CEFR.md.")
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CORPUS).decode().strip() != REVISION:
        raise SystemExit(f"Ожидается ревизия CEFR-SP {REVISION}")
    parts = {"train": [], "dev": []}
    if include_test:
        parts["test"] = []
    ids = hashlib.sha256()
    for key, excluded in sorted(EXCLUSIONS.items()):
        source, part = key.split("/")
        name = source.replace("-", "").replace("Auto", "auto")
        path = f"CEFR-SP/{source}/CEFR-SP_{name}_{part}.txt"
        data = subprocess.check_output(["git", "show", f"{REVISION}:{path}"], cwd=CORPUS)
        for number, line in enumerate(data.decode("utf-8").splitlines(), 1):
            if number in excluded:
                continue
            text, first, second = line.split("\t")
            text = text.strip()
            if not text or not all(label in "123456" and len(label) == 1 for label in (first, second)):
                raise ValueError(f"Ошибка формата в {path}, строка {number}")
            row_id = f"{REVISION}\t{path}\t{number}"
            ids.update(f"{row_id}\n".encode())
            if part in parts:
                parts[part].append((row_id, source, text, max(int(first), int(second)), first == second))
    expected = {"train": 7165, "dev": 1364, "test": 1455}
    if ids.hexdigest() != ID_HASH or any(len(rows) != expected[part] for part, rows in parts.items()):
        raise SystemExit("Список ID CEFR-SP не совпадает с протоколом. Обучение остановлено.")
    print(f"SHA-256 списка ID: {ids.hexdigest()}", flush=True)
    return {
        part: pd.DataFrame(rows, columns=["id", "source", "text", "level", "agreement"])
        for part, rows in parts.items()
    }


def score(y, prediction):
    # Целая сумма ошибок и точные дроби исключают округление при выборе.
    error = int(np.abs(y - prediction).sum())
    f1 = Fraction()
    for level in range(1, len(LEVELS) + 1):
        actual = y == level
        predicted = prediction == level
        denominator = int(actual.sum() + predicted.sum())
        if denominator:
            f1 += Fraction(2 * int((actual & predicted).sum()), denominator)
    return error, -f1 / len(LEVELS)


def fit_models(train, dev):
    y = train.level.to_numpy()
    truth = dev.level.to_numpy()
    weights = 1 / np.sqrt(np.bincount(y)[y])
    weights /= weights.mean()
    features = {}
    for size in (1, 2):
        tfidf = TfidfVectorizer(ngram_range=(1, size), token_pattern=r"(?u)\b\w+\b", min_df=2)
        features[size] = tfidf, tfidf.fit_transform(train.text), tfidf.transform(dev.text)

    winners = {}
    records = []
    for family in ("multiclass", "ordinal"):
        best = None
        targets = [y] if family == "multiclass" else [y > k for k in range(1, 6)]
        for size, alpha, weighted in itertools.product((1, 2), (10, 1, 0.1), (False, True)):
            tfidf, x, validation = features[size]
            classifiers = [
                LogisticRegression(alpha=alpha, solver="lbfgs", max_iter=2000, tol=1e-4)
                .fit(x, target, sample_weight=weights if weighted else None)
                for target in targets
            ]
            prediction, violations = predict_levels(classifiers, validation)
            rank = score(truth, prediction)
            config = {"family": family, "ngram_range": [1, size], "alpha": alpha, "weighted": weighted}
            records.append({**config, "mae": rank[0] / len(truth), "macro_f1": float(-rank[1]),
                            "threshold_violations": violations})
            if best is None or rank < best[0]:
                best = rank, {"config": config, "tfidf": tfidf, "classifiers": classifiers}
            print(f"dev: {len(records)}/24", flush=True)
        winners[family] = best
    selected = min(winners, key=lambda family: winners[family][0])
    return selected, {family: item[1] for family, item in winners.items()}, records


def length_baseline(dev):
    lengths = np.array([len(WORDS.findall(s)) for s in dev.text])
    truth = dev.level.to_numpy()
    thresholds = itertools.combinations(range(4, 31, 2), 5)

    def rank(bounds):
        return score(truth, 1 + np.searchsorted(bounds, lengths, side="left"))

    bounds = min(thresholds, key=rank)
    error, negative_f1 = rank(bounds)
    return {"thresholds": bounds, "mae": error / len(truth), "macro_f1": float(-negative_f1)}


def main():
    parts = load_data()
    train, dev = parts["train"], parts["dev"]
    with threadpool_limits(limits=1):
        selected, winners, records = fit_models(train, dev)
        baseline = length_baseline(dev)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "revision": REVISION, "id_sha256": ID_HASH, "python": sys.version.split()[0],
        "versions": {p: version(p) for p in (
            "scikit-learn", "numpy", "scipy", "pandas", "joblib", "threadpoolctl"
        )},
        "selected": winners[selected]["config"], "dev": records, "length_baseline_dev": baseline,
        "winners": {},
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=MODEL_PATH.parent) as temp:
        for family, bundle in winners.items():
            output = Path(temp) / f"{family}.joblib"
            joblib.dump(bundle, output, compress=3)
            digest = hashlib.sha256(output.read_bytes()).hexdigest()
            report["winners"][family] = {"config": bundle["config"], "sha256": digest}
        report["model_sha256"] = report["winners"][selected]["sha256"]
        for family in winners:
            target = MODEL_PATH if family == selected else MODEL_PATH.with_name("comparison.joblib")
            (Path(temp) / f"{family}.joblib").replace(target)
    results = ROOT / "runs/local/dev.json"
    results.parent.mkdir(parents=True, exist_ok=True)
    pending = results.with_suffix(".tmp")
    pending.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pending.replace(results)
    print("Selected on dev:", report["selected"], report["model_sha256"])


if __name__ == "__main__":
    main()
