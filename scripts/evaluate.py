"""Проверка зафиксированных моделей и мониторинг на размеченных предложениях."""

import argparse
import hashlib
import io
import json
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from cefr import LEVELS, MODEL_PATH, predict_bundle
from scripts.train import ID_HASH, REVISION, ROOT, WORDS, load_data

RUNS = ROOT / "runs/local"
LABELS = np.arange(1, len(LEVELS) + 1)


def load_models(report, ridge_report=None):
    if report["id_sha256"] != ID_HASH or report["revision"] != REVISION:
        raise SystemExit("Отчёт обучения относится к другой версии данных.")
    if report["python"] != sys.version.split()[0] or any(
        version(pkg) != value for pkg, value in report["versions"].items()
    ):
        raise SystemExit("Версии зависимостей отличаются от окружения обучения.")
    if set(report["winners"]) != {"multiclass", "ordinal"}:
        raise SystemExit("Для сравнения нужны обе регрессии.")
    selected = report["winners"][report["selected"]["family"]]
    if selected["config"] != report["selected"] or selected["sha256"] != report["model_sha256"]:
        raise SystemExit("Выбранная модель не совпадает с отчётом обучения.")
    models = {}
    ridge_active = (ridge_report is not None and ridge_report.get("activated")
                    and hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
                    == ridge_report["candidate_sha256"])
    for family, metadata in report["winners"].items():
        if family != report["selected"]["family"]:
            path = MODEL_PATH.with_name("comparison.joblib")
        elif ridge_active:
            path = MODEL_PATH.with_name("cefr-before-ridge.joblib")
        else:
            path = MODEL_PATH
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != metadata["sha256"]:
            raise SystemExit(f"Контрольная сумма {path.name} не совпадает с отчётом обучения.")
        bundle = joblib.load(io.BytesIO(raw))
        if bundle["config"] != metadata["config"]:
            raise SystemExit(f"Настройки {path.name} не совпадают с отчётом обучения.")
        models[family] = bundle
    if ridge_active:
        if (ridge_report["data_revision"] != REVISION or ridge_report["id_sha256"] != ID_HASH
                or ridge_report.get("test_used") is not False):
            raise SystemExit("Отчёт Ridge относится к другой версии данных или использует test.")
        raw = MODEL_PATH.read_bytes()
        bundle = joblib.load(io.BytesIO(raw))
        if bundle["config"]["family"] != "ridge" or bundle["id_sha256"] != ID_HASH:
            raise SystemExit("Настройки Ridge не совпадают с отчётом.")
        models["ridge"] = bundle
    return models, ridge_active


def predict(texts, models, thresholds, ids):
    lengths = [len(WORDS.findall(text)) for text in texts]
    predictions = {"length": 1 + np.searchsorted(thresholds, lengths, side="left")}
    with threadpool_limits(limits=1):
        for family, bundle in models.items():
            predictions[family] = predict_bundle(bundle, texts)
    for family, values in predictions.items():
        if len(values) != len(texts):
            raise ValueError(f"{family}: неполный прогон или прогноз вне шкалы CEFR")
        invalid = np.flatnonzero(~np.isin(values, LABELS))
        if invalid.size:
            raise ValueError(f"{family}: прогноз вне шкалы CEFR для {ids.iloc[invalid[0]]}")
    return predictions


def metrics(truth, predicted):
    errors = predicted - truth
    present = np.unique(truth)
    by_level = {}
    for number in present:
        group = errors[truth == number]
        actual = truth == number
        assigned = predicted == number
        correct = int(np.sum(actual & assigned))
        assigned_n = int(assigned.sum())
        denominator = int(actual.sum()) + assigned_n
        by_level[LEVELS[number - 1]] = {
            "n": len(group), "predicted_n": assigned_n,
            "precision": correct / assigned_n if assigned_n else 0.0,
            "recall": float(np.mean(group == 0)),
            "f1": 2 * correct / denominator if denominator else 0.0,
            "mae": float(np.abs(group).mean()),
        }
    return {
        "n": len(truth),
        "accuracy": float(np.mean(errors == 0)),
        "mae": float(np.abs(errors).mean()),
        "macro_f1": float(f1_score(truth, predicted, labels=present, average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(truth, predicted, labels=LABELS, weights="quadratic"))
        if len(present) > 1 or len(np.unique(predicted)) > 1 else None,
        "large_error_rate": float(np.mean(np.abs(errors) >= 2)),
        "large_error_n": int(np.sum(np.abs(errors) >= 2)),
        "under_by_2_or_more": int(np.sum(errors <= -2)),
        "over_by_2_or_more": int(np.sum(errors >= 2)),
        "matrix": confusion_matrix(truth, predicted, labels=LABELS).tolist(),
        "by_level": by_level,
    }


def summarize(rows, predictions):
    groups = {
        "all": np.ones(len(rows), dtype=bool),
        "SCoRE": rows.source.to_numpy() == "SCoRE",
        "Wiki-Auto": rows.source.to_numpy() == "Wiki-Auto",
        "agreement": rows.agreement.to_numpy(),
        "disagreement": ~rows.agreement.to_numpy(),
    }
    truth = rows.level.to_numpy()
    return {
        group: {name: metrics(truth[mask], values[mask]) for name, values in predictions.items()}
        for group, mask in groups.items() if mask.any()
    }


def acceptance(model, baseline):
    return {
        "accuracy_at_least_0.60": model["accuracy"] >= 0.60,
        "mae_at_most_0.60": model["mae"] <= 0.60,
        "large_error_rate_at_most_0.05": model["large_error_rate"] <= 0.05,
        "accuracy_above_length": model["accuracy"] > baseline["accuracy"],
        "mae_at_most_length": model["mae"] <= baseline["mae"],
    }


def compare_pair(rows, predictions):
    """Пара Wiki-Auto, зафиксированная до выбора модели."""
    examples = []
    for number in (29, 232):
        row_id = f"{REVISION}\tCEFR-SP/Wiki-Auto/CEFR-SP_Wikiauto_test.txt\t{number}"
        index = rows.index[rows.id == row_id].item()
        examples.append({
            "id": row_id,
            "words": len(WORDS.findall(rows.at[index, "text"])),
            "reference": LEVELS[rows.at[index, "level"] - 1],
            "predictions": {name: LEVELS[values[index] - 1] for name, values in predictions.items()},
        })
    return examples


def monitor(current, previous):
    if (previous["id_sha256"] != current["id_sha256"] or previous["split"] != "dev"
            or previous["selected"] != current["selected"]):
        raise SystemExit("Для мониторинга нужны одинаковые данные dev.")
    before = previous["metrics"]["all"][previous["selected"]]
    after = current["metrics"]["all"][current["selected"]]
    delta = {key: after[key] - before[key] for key in ("accuracy", "mae", "macro_f1", "large_error_rate")}
    recall_delta = {
        level: stats["recall"] - before["by_level"][level]["recall"]
        for level, stats in after["by_level"].items()
    }
    return {
        "previous_model_sha256": previous["model_sha256"],
        "delta": delta,
        "recall_delta": recall_delta,
        "review_needed": delta["mae"] > 0 or delta["macro_f1"] < 0
        or delta["accuracy"] < 0 or delta["large_error_rate"] > 0
        or any(change < 0 for change in recall_delta.values()),
    }


def evaluate_selected_ridge():
    """Повторно проверить активный Ridge на ранее изученной dev из CEFR-SP."""
    from research.experiment_ridge_accuracy import load_part
    from research.train_selected_ridge import EXPECTED_CUTOFFS, OUTPUT_REPORT, SELECTED, SELECTION_REPORT

    selection = json.loads(SELECTION_REPORT.read_text(encoding="utf-8"))
    training = json.loads(OUTPUT_REPORT.read_text(encoding="utf-8"))
    if (selection["selected"] != SELECTED or selection["data_revision"] != REVISION
            or selection["test_used"] is not False or training["variant"] != SELECTED
            or training["data_revision"] != REVISION
            or training["train_id_sha256"] != selection["train_id_sha256"]
            or training["test_used"] is not False or training["dev_used"] is not False
            or training["cutoffs"] != EXPECTED_CUTOFFS):
        raise SystemExit("Отчёт выбранной модели не совпадает с зафиксированным протоколом.")
    if training["python"] != sys.version.split()[0] or any(
        version(pkg) != value for pkg, value in training["versions"].items()
    ):
        raise SystemExit("Версии зависимостей отличаются от окружения обучения.")
    raw = MODEL_PATH.read_bytes()
    model_sha = hashlib.sha256(raw).hexdigest()
    if model_sha != training["model_sha256"]:
        raise SystemExit("SHA-256 активной модели не совпадает с отчётом обучения.")
    bundle = joblib.load(io.BytesIO(raw))
    if (bundle["config"] != training["config"]
            or bundle["config"].get("family") != "ridge_structure"
            or bundle["config"].get("variant") != SELECTED
            or bundle["cutoffs"] != EXPECTED_CUTOFFS
            or bundle["data_revision"] != REVISION
            or bundle["train_id_sha256"] != selection["train_id_sha256"]):
        raise SystemExit("Содержимое активной модели не совпадает с отчётом обучения.")

    rows, dev_hash = load_part("dev")
    if dev_hash != selection["dev_id_sha256"] or set(rows.level) != set(LABELS):
        raise SystemExit("Размеченная dev не совпадает с исследованием или содержит не все уровни.")
    thresholds = [4, 6, 12, 22, 30]  # Пороги выбраны на той же dev: сравнение только описательное.
    predictions = predict(rows.text, {SELECTED: bundle}, thresholds, rows.id)
    now = datetime.now(timezone.utc)
    output = RUNS / f"monitor/selected-ridge/{now:%Y%m%dT%H%M%S%fZ}"
    history = sorted(output.parent.glob("*/metrics.json"))
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    worktree_dirty = bool(subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=normal"], cwd=ROOT))
    code_hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                   for name in ("scripts/evaluate.py", "cefr.py", "research/experiment_ridge_accuracy.py",
                                "research/train_selected_ridge.py", "scripts/train.py")}
    report = {
        "created_at": now.isoformat(), "project_revision": revision,
        "project_worktree_dirty": worktree_dirty, "code_sha256": code_hashes,
        "python": sys.version.split()[0], "versions": training["versions"],
        "split": "dev", "independent_evaluation": False,
        "limitation": "CEFR-SP dev was inspected during model selection; document independence is unverified.",
        "selected": SELECTED, "model_sha256": model_sha, "model_config": bundle["config"],
        "model_cutoffs": bundle["cutoffs"], "model_trained_at": training["created_at"],
        "training_report_sha256": hashlib.sha256(OUTPUT_REPORT.read_bytes()).hexdigest(),
        "selection_report_sha256": hashlib.sha256(SELECTION_REPORT.read_bytes()).hexdigest(),
        "data_revision": REVISION, "train_id_sha256": training["train_id_sha256"],
        "id_sha256": dev_hash, "length_baseline_thresholds": thresholds,
        "length_baseline_limitation": "Thresholds were previously selected on this same dev.",
        "n": len(rows), "levels": LEVELS, "metrics": summarize(rows, predictions),
    }
    if history:
        previous = json.loads(history[-1].read_text(encoding="utf-8"))
        report["monitor"] = monitor(report, previous)
        report["monitor"]["previous_report"] = str(history[-1].relative_to(ROOT))
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame({"id": rows.id, "reference": rows.level,
                  **predictions}).to_csv(output / "predictions.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    result = report["metrics"]["all"][SELECTED]
    print(f"Previously reviewed dev, n={len(rows)}; independent evaluation: no")
    print(f"{SELECTED}: Accuracy={result['accuracy']:.4f}, MAE={result['mae']:.4f}, "
          f"Macro-F1={result['macro_f1']:.4f}, errors >= 2: {result['large_error_rate']:.2%}")
    if "monitor" in report:
        print(f"Review needed: {report['monitor']['review_needed']}")
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Однократная итоговая проверка на test")
    args = parser.parse_args()
    if MODEL_PATH.is_file() and joblib.load(MODEL_PATH).get("config", {}).get("family") == "ridge_structure":
        if args.test:
            raise SystemExit("Выбранный Ridge нельзя оценивать на уже просмотренном test.")
        evaluate_selected_ridge()
        return
    split = "test" if args.test else "dev"
    training = json.loads((RUNS / "dev.json").read_text(encoding="utf-8"))
    ridge_path = RUNS / "ridge-candidate.json"
    ridge_report = json.loads(ridge_path.read_text(encoding="utf-8")) if ridge_path.exists() else None
    models, ridge_active = load_models(training, ridge_report)
    selected = "ridge" if ridge_active else training["selected"]["family"]
    if args.test and ridge_active:
        raise SystemExit("Ridge-кандидат проверяется только на dev; для итоговой оценки нужен новый независимый набор.")
    thresholds = training["length_baseline_dev"]["thresholds"]
    now = datetime.now(timezone.utc)
    output = RUNS / ("test" if args.test else f"monitor/{now:%Y%m%dT%H%M%S%fZ}")
    if args.test and output.exists():
        raise SystemExit("Контрольный прогон уже зафиксирован в runs/local/test.")
    rows = load_data(include_test=args.test)[split]
    if len(thresholds) != 5 or sorted(set(thresholds)) != thresholds or any(
        t not in range(4, 31, 2) for t in thresholds
    ):
        raise SystemExit("Пороги длины не соответствуют протоколу.")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    output.mkdir(parents=True, exist_ok=False)
    # Фиксируем настройки до первого прогноза. После начала прогона сохраняем и ошибки.
    (output / "training.json").write_text(json.dumps(training, indent=2), encoding="utf-8")
    if ridge_active:
        (output / "ridge-candidate.json").write_text(json.dumps(ridge_report, indent=2), encoding="utf-8")
    try:
        predictions = predict(rows.text, models, thresholds, rows.id)
    except Exception as error:
        (output / "failure.txt").write_text(str(error), encoding="utf-8")
        raise
    pd.DataFrame({"id": rows.id, **predictions}).to_csv(output / "predictions.csv", index=False)
    report = {
        "created_at": now.isoformat(), "project_revision": revision, "split": split, "selected": selected,
        "model_sha256": ridge_report["candidate_sha256"] if ridge_active else training["model_sha256"],
        "id_sha256": ID_HASH,
        "levels": LEVELS, "metrics": summarize(rows, predictions),
    }
    overall = report["metrics"]["all"]
    if args.test:
        report["acceptance"] = acceptance(overall[selected], overall["length"])
        report["length_pair"] = compare_pair(rows, predictions)
    else:
        history = sorted(output.parent.glob("*/metrics.json"))
        if history:
            previous = json.loads(history[-1].read_text(encoding="utf-8"))
            report["monitor"] = monitor(report, previous)
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, m in overall.items():
        print(f"{split} {name}: Accuracy={m['accuracy']:.4f}, MAE={m['mae']:.4f}, "
              f"Macro-F1={m['macro_f1']:.4f}, errors >= 2: {m['large_error_rate']:.2%}")
    print(report.get("monitor", report.get("acceptance", "")))
    print(output)


if __name__ == "__main__":
    main()
