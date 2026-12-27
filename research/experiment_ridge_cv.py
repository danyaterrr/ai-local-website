"""Вложенная проверка порогов Ridge на train и описательное сравнение на dev.

Часть test CEFR-SP не открывается. Результаты dev не меняют правило поиска.
"""

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from research.experiment_ridge_boundaries import fit_predict, metrics
from scripts.train import CORPUS, EXCLUSIONS, REVISION, ROOT

SEED = 42
BASE = (1.5, 2.5, 3.5, 4.5, 5.5)
CURRENT = (1.9, 2.5, 3.5, 4.5, 5.1)


def load_train_dev():
    """Читать только две разрешённые части закреплённой ревизии источника."""
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CORPUS, text=True).strip()
    if revision != REVISION:
        raise SystemExit(f"Expected CEFR-SP revision {REVISION}; found {revision}")
    digest = hashlib.sha256()
    parts = {}
    for part in ("train", "dev"):
        rows = []
        for source, filename in (("SCoRE", "SCoRE"), ("Wiki-Auto", "Wikiauto")):
            path = f"CEFR-SP/{source}/CEFR-SP_{filename}_{part}.txt"
            content = subprocess.check_output(["git", "show", f"{REVISION}:{path}"], cwd=CORPUS, text=True)
            for number, line in enumerate(content.splitlines(), 1):
                if number in EXCLUSIONS[f"{source}/{part}"]:
                    continue
                sentence, first, second = line.split("\t")
                if (len(first) != 1 or first not in "123456"
                        or len(second) != 1 or second not in "123456" or not sentence.strip()):
                    raise ValueError(f"Invalid source row: {path}:{number}")
                row_id = f"{REVISION}\t{path}\t{number}"
                digest.update(f"{row_id}\n".encode())
                rows.append((row_id, source, sentence.strip(), max(int(first), int(second))))
        parts[part] = pd.DataFrame(rows, columns=["id", "source", "text", "level"])
    if (len(parts["train"]), len(parts["dev"])) != (7165, 1364):
        raise SystemExit("Unexpected partition sizes")
    return parts, digest.hexdigest()


def decode(raw, cutoffs):
    return np.searchsorted(cutoffs, raw, side="right") + 1


def quick_score(y, prediction):
    cm = np.bincount((y - 1) * 6 + prediction - 1, minlength=36).reshape(6, 6)
    true = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    correct = cm.diagonal()
    precision = np.divide(correct, predicted, out=np.zeros(6), where=predicted != 0)
    recall = np.divide(correct, true, out=np.zeros(6), where=true != 0)
    f1 = np.divide(2 * correct, true + predicted, out=np.zeros(6), where=(true + predicted) != 0)
    distances = np.abs(np.arange(6)[:, None] - np.arange(6)[None, :])
    return {
        "accuracy": float(correct.sum() / len(y)),
        "mae": float((cm * distances).sum() / len(y)),
        "macro_f1": float(f1.mean()),
        "errors_2_rate": float(cm[distances >= 2].sum() / len(y)),
        "precision": precision,
        "recall": recall,
    }


def select_cutoffs(raw, y):
    """Заранее заданный поиск Macro-F1 с ограничениями по внутренним прогнозам вне фолдов."""
    reference = quick_score(y, decode(raw, BASE))
    best = None
    best_rank = None
    for low in np.round(np.arange(1.5, 2.101, 0.1), 2):
        for middle in np.round(np.arange(4.3, 4.701, 0.1), 2):
            for high in np.round(np.arange(5.0, 5.501, 0.1), 2):
                cutoffs = (float(low), 2.5, 3.5, float(middle), float(high))
                score = quick_score(y, decode(raw, cutoffs))
                if (score["mae"] > reference["mae"] + 0.01
                        or score["accuracy"] < reference["accuracy"] - 0.01
                        or score["errors_2_rate"] > reference["errors_2_rate"] + 0.005
                        or min(score["precision"][0], score["precision"][5]) < 0.50
                        or np.any(score["recall"][1:5] < reference["recall"][1:5] - 0.03)):
                    continue
                rank = (score["macro_f1"], -score["mae"], score["accuracy"],
                        -score["errors_2_rate"], -abs(low - 1.5) - abs(high - 5.5))
                if best_rank is None or rank > best_rank:
                    best, best_rank = cutoffs, rank
    return best or BASE


def oof_raw(frame, folds):
    y = frame.level.to_numpy()
    raw = np.empty(len(frame))
    for fit, valid in StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED).split(frame.text, y):
        raw[valid] = fit_predict(frame.text.iloc[fit], y[fit], frame.text.iloc[valid])
    return raw


def report_for(y, prediction):
    result = metrics(y, prediction)
    result["errors_2_rate"] = result["errors_2_or_more"] / len(y)
    result["confusion"] = confusion_matrix(y, prediction, labels=range(1, 7)).tolist()
    result["predicted_counts"] = np.bincount(prediction, minlength=7)[1:].tolist()
    return result


def main():
    parts, id_hash = load_train_dev()
    train, dev = parts["train"], parts["dev"]
    y = train.level.to_numpy()
    outer_raw = np.empty(len(train))
    nested_prediction = np.empty(len(train), dtype=int)
    folds = []
    with threadpool_limits(limits=1):
        for number, (fit, valid) in enumerate(StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED).split(train.text, y), 1):
            inner = train.iloc[fit].reset_index(drop=True)
            inner_raw = oof_raw(inner, 3)
            cutoffs = select_cutoffs(inner_raw, inner.level.to_numpy())
            outer_raw[valid] = fit_predict(train.text.iloc[fit], y[fit], train.text.iloc[valid])
            nested_prediction[valid] = decode(outer_raw[valid], cutoffs)
            folds.append({"fold": number, "cutoffs": cutoffs, "size": len(valid)})
            print(f"Outer fold {number}/4: {cutoffs}", flush=True)

        # Выбираем окончательные пороги, не просматривая dev.
        final_cutoffs = select_cutoffs(outer_raw, y)
        dev_raw = fit_predict(train.text, y, dev.text)

    truth = dev.level.to_numpy()
    current_dev = decode(dev_raw, CURRENT)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "source_revision": REVISION, "train_dev_id_sha256": id_hash,
        "seed": SEED, "test_used": False,
        "outer_folds": folds, "final_cutoffs": final_cutoffs,
        "search": {"low": [1.5, 2.1, 0.1], "B2_C1": [4.3, 4.7, 0.1], "high": [5.0, 5.5, 0.1],
                   "objective": "max macro-F1; then min MAE; then max accuracy",
                   "constraints_vs_uncalibrated": {"max_mae_increase": 0.01, "max_accuracy_drop": 0.01,
                      "max_errors_2_rate_increase": 0.005, "min_A1_C2_precision": 0.5,
                      "max_middle_level_recall_drop": 0.03}},
        "train_nested_oof": {
            "base": report_for(y, decode(outer_raw, BASE)),
            "current": report_for(y, decode(outer_raw, CURRENT)),
            "new": report_for(y, nested_prediction),
        },
        "dev": {
            "base": report_for(truth, decode(dev_raw, BASE)),
            "current": report_for(truth, current_dev),
            "new": report_for(truth, decode(dev_raw, final_cutoffs)),
        },
        "dev_error_slices_current": {},
        "versions": {name: version(name) for name in ("scikit-learn", "numpy", "scipy", "pandas", "joblib", "threadpoolctl")},
    }
    distances = np.abs(truth - current_dev)
    for source in sorted(dev.source.unique()):
        mask = dev.source.to_numpy() == source
        report["dev_error_slices_current"][source] = {
            "size": int(mask.sum()), "errors": int((distances[mask] > 0).sum()),
            "errors_2_or_more": int((distances[mask] >= 2).sum())}
    target = ROOT / "runs/local/ridge-cv.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"final_cutoffs": final_cutoffs, "train_nested_oof": report["train_nested_oof"],
                      "dev": report["dev"], "error_slices": report["dev_error_slices_current"]}, indent=2))


if __name__ == "__main__":
    main()
