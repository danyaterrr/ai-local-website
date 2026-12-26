"""Diagnose CEFR-SP to ReadMe++ transfer without changing the app model.

ReadMe++ has already been inspected. Every result here is exploratory and must
not be used as an independent estimate or for selecting a deployed model.
"""

import hashlib
import json
import re
import subprocess
from collections import Counter

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from cefr import LEVELS, MODEL_PATH, predict_bundle, structural_features
from research.evaluate_readmepp_residual import read_source
from research.experiment_ridge_accuracy import load_part
from scripts.train import CORPUS, EXCLUSIONS, REVISION, ROOT


def expert_scores(part):
    result = {}
    for source, filename in (("SCoRE", "SCoRE"), ("Wiki-Auto", "Wikiauto")):
        path = f"CEFR-SP/{source}/CEFR-SP_{filename}_{part}.txt"
        data = subprocess.check_output(["git", "show", f"{REVISION}:{path}"], cwd=CORPUS)
        for number, line in enumerate(data.decode("utf-8").splitlines(), 1):
            if number in EXCLUSIONS[f"{source}/{part}"]:
                continue
            _, first, second = line.split("\t")
            result[f"{REVISION}\t{path}\t{number}"] = (int(first), int(second))
    return result


def transform(bundle, sentences):
    return hstack([
        bundle["word"].transform(sentences), bundle["char"].transform(sentences),
        0.25 * bundle["scaler"].transform(structural_features(sentences)),
    ], format="csr")


def summary(truth, predicted):
    delta = predicted - truth
    return {"n": len(truth), "accuracy": float(np.mean(delta == 0)),
            "mae": float(np.mean(np.abs(delta))), "mean_signed_error": float(np.mean(delta)),
            "errors_2_or_more": int(np.sum(np.abs(delta) >= 2)),
            "reference_mean": float(np.mean(truth)), "prediction_mean": float(np.mean(predicted))}


def by_domain(rows, truth, predicted):
    domains = np.asarray([row["domain"] for row in rows])
    return {domain: summary(truth[domains == domain], predicted[domains == domain])
            for domain in sorted(set(domains))}


def length_by_level(texts, labels):
    lengths = np.asarray([len(re.findall(r"\w+", text)) for text in texts])
    return {LEVELS[level - 1]: {
        "n": int((labels == level).sum()),
        "mean_words": float(np.mean(lengths[labels == level])),
        "median_words": float(np.median(lengths[labels == level])),
    } for level in range(1, 7) if np.any(labels == level)}


def main():
    train, train_hash = load_part("train")
    dev, dev_hash = load_part("dev")
    scores = {part: expert_scores(part) for part in ("train", "dev")}
    for part, frame in (("train", train), ("dev", dev)):
        if set(frame.id) != set(scores[part]):
            raise SystemExit(f"CEFR-SP {part} IDs do not match expert labels")
    selected = joblib.load(MODEL_PATH)
    model_report = json.loads((ROOT / "runs/local/selected-ridge.json").read_text(encoding="utf-8"))
    model_sha = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    if (selected["config"].get("variant") != "ridge_structure_1.7_5.3"
            or selected["train_id_sha256"] != train_hash
            or model_sha != model_report["model_sha256"]):
        raise SystemExit("Active model is not the selected train-only Ridge")
    rows, texts, _ = read_source()
    included = [row for row in rows if row["reason"] == "included"]
    readme_texts = [texts[row["id"]] for row in included]
    readme_y = np.asarray([LEVELS.index(row["level"]) + 1 for row in included])
    if len(included) != 651:
        raise SystemExit("ReadMe++ residual changed")

    train_max = train.level.to_numpy()
    train_min = np.asarray([min(scores["train"][row_id]) for row_id in train.id])
    train_mean = np.asarray([np.mean(scores["train"][row_id]) for row_id in train.id])
    dev_max = dev.level.to_numpy()
    dev_min = np.asarray([min(scores["dev"][row_id]) for row_id in dev.id])
    dev_texts = dev.text.tolist()
    weights = np.bincount(train_max)[train_max].astype(float) ** -0.5
    weights /= weights.mean()
    results = {}
    with threadpool_limits(limits=1):
        x_train = transform(selected, train.text.tolist())
        x_dev = transform(selected, dev_texts)
        x_readme = transform(selected, readme_texts)
        for name, target in (("upper_expert", train_max), ("lower_expert", train_min),
                             ("mean_experts", train_mean)):
            model = selected["model"] if name == "upper_expert" else Ridge(
                alpha=1, solver="lsqr").fit(x_train, target, sample_weight=weights)
            dev_pred = np.searchsorted(selected["cutoffs"], model.predict(x_dev), side="right") + 1
            readme_pred = np.searchsorted(selected["cutoffs"], model.predict(x_readme), side="right") + 1
            if name == "upper_expert" and not np.array_equal(
                readme_pred, predict_bundle(selected, readme_texts)
            ):
                raise SystemExit("Current model prediction does not match app prediction")
            results[name] = {
                "cefr_dev_upper_reference": summary(dev_max, dev_pred),
                "cefr_dev_lower_reference": summary(dev_min, dev_pred),
                "readmepp": summary(readme_y, readme_pred),
                "readmepp_by_domain": by_domain(included, readme_y, readme_pred),
                "readmepp_predicted_levels": dict(zip(LEVELS, np.bincount(readme_pred, minlength=7)[1:].tolist())),
            }
    report = {
        "warning": "Exploratory diagnosis on previously inspected ReadMe++; not independent validation",
        "cefr_revision": REVISION, "cefr_train_id_sha256": train_hash,
        "cefr_dev_id_sha256": dev_hash, "readmepp_size": len(included),
        "model_sha256": model_sha,
        "class_weights": "fixed from upper CEFR-SP train labels for all alternatives",
        "tfidf_and_scaler": "fixed from selected train-only Ridge for all alternatives",
        "cutoffs": selected["cutoffs"],
        "expert_gap": {
            "train": {"mean_upper_minus_lower": float(np.mean(train_max - train_min)),
                      "counts": dict(sorted(Counter((train_max - train_min).tolist()).items()))},
            "dev": {"mean_upper_minus_lower": float(np.mean(dev_max - dev_min)),
                    "counts": dict(sorted(Counter((dev_max - dev_min).tolist()).items()))},
        },
        "length_by_level": {
            "cefr_train_upper": length_by_level(train.text, train_max),
            "readmepp": length_by_level(readme_texts, readme_y),
        },
        "cefr_train_source_levels": {
            source: dict(zip(LEVELS, np.bincount(train_max[train.source == source], minlength=7)[1:].tolist()))
            for source in sorted(train.source.unique())
        },
        "cefr_train_majority_baseline_on_readmepp": {
            "level": LEVELS[int(np.bincount(train_max).argmax()) - 1],
            **summary(readme_y, np.full(len(readme_y), np.bincount(train_max).argmax())),
        },
        "results": results,
    }
    output = ROOT / "runs/local/readme-shift.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
