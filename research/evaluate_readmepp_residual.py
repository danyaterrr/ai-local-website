"""Freeze and compare the unreviewed ReadMe++ A1-C1 residual without tuning.

Run ``prepare`` before ``evaluate``. Only CEFR-SP train is opened to reproduce
the previously fixed Ridge baseline; CEFR-SP test is never read.
"""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.metrics import accuracy_score, confusion_matrix, mean_absolute_error
from sklearn.metrics import precision_recall_fscore_support
from threadpoolctl import threadpool_limits

from cefr import LEVELS, MODEL_PATH, predict_bundle
from research.experiment_ridge_accuracy import CUTOFFS, REVISION as CEFR_REVISION
from research.experiment_ridge_accuracy import fit_variant, load_part

ROOT = Path(__file__).resolve().parent.parent
README_ROOT = ROOT / "data/private/readmepp"
README_REVISION = "b7b6d0808ad2e12c77867a0563ba7b229cbaf911"
MANIFEST = ROOT / "docs/results/readmepp-651-selection.csv"
REPORT = ROOT / "docs/results/readmepp-651-results.json"
LOCAL_PREDICTIONS = ROOT / "runs/local/readmepp-651/predictions.csv"
SELECTION_REPORT = ROOT / "docs/results/ridge-accuracy.json"
MODEL_REPORT = ROOT / "runs/local/selected-ridge.json"
PRIOR_NAME = "current"
SELECTED_NAME = "ridge_structure_1.7_5.3"
EXPECTED_COUNTS = {1: 36, 2: 151, 3: 137, 4: 228, 5: 99}
ALLOWED = {
    ("Guides", "Recipes"), ("Captions", "Image Captions"),
    ("Captions", "Video Captions"), ("Dialogue", "Open-domain"),
    ("Finance", "Finance"),
}
# Fixed IDs from the earlier macOS NaturalLanguage audit. Its language check
# rejected one row; its English sentence tokenizer rejected seven more.
LANGUAGE_EXCLUSIONS = {("readme_en_test.xlsx", 121)}
SENTENCE_EXCLUSIONS = {
    ("readme_en_train.xlsx", 341), ("readme_en_train.xlsx", 419),
    ("readme_en_train.xlsx", 478), ("readme_en_train.xlsx", 1604),
    ("readme_en_train.xlsx", 2014), ("readme_en_train.xlsx", 2032),
    ("readme_en_val.xlsx", 260),
}
INSPECTED_EXAMPLES = {
    ("readme_en_test.xlsx", 25), ("readme_en_test.xlsx", 32),
}
FIELDS = ("id", "file", "row", "level", "domain", "subdomain", "reason")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def git(*args, cwd):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def read_source():
    if git("rev-parse", "HEAD", cwd=README_ROOT) != README_REVISION:
        raise SystemExit("ReadMe++ revision changed")
    rows = []
    texts = {}
    workbook_sha256 = {}
    for path in sorted((README_ROOT / "dataset/en").glob("*.xlsx")):
        relative = f"dataset/en/{path.name}"
        if git("hash-object", relative, cwd=README_ROOT) != git(
            "rev-parse", f"{README_REVISION}:{relative}", cwd=README_ROOT
        ):
            raise SystemExit(f"Modified ReadMe++ workbook: {path.name}")
        workbook_sha256[path.name] = sha256(path.read_bytes())
        frame = pd.read_excel(path)
        if list(frame.columns) != ["Domain", "Sub-domain", "Paragraph", "Context", "Sentence", "Rating"]:
            raise SystemExit(f"ReadMe++ columns changed: {path.name}")
        for index, record in frame.iterrows():
            row = index + 2
            key = (path.name, row)
            level = int(record["Rating"])
            sentence = str(record["Sentence"]).strip()
            domain, subdomain = str(record["Domain"]), str(record["Sub-domain"])
            if level not in range(1, 7) or not sentence:
                raise SystemExit(f"Invalid label or sentence at {path.name}:{row}")
            if not (domain == "Wikipedia" or (domain, subdomain) in ALLOWED):
                reason = "source_not_preapproved"
            elif key in LANGUAGE_EXCLUSIONS:
                reason = "language_not_english"
            elif key in SENTENCE_EXCLUSIONS:
                reason = "sentence_segments_not_one"
            elif level == 6:
                reason = "previously_scored_c2"
            elif key in INSPECTED_EXAMPLES:
                reason = "previously_inspected_example"
            else:
                reason = "included"
            row_id = f"{README_REVISION}:{path.name}:{row}"
            rows.append({"id": row_id, "file": path.name, "row": row,
                         "level": LEVELS[level - 1], "domain": domain,
                         "subdomain": subdomain, "reason": reason})
            if reason == "included":
                texts[row_id] = sentence
    reasons = Counter(row["reason"] for row in rows)
    expected_reasons = {"source_not_preapproved": 2134, "language_not_english": 1,
                        "sentence_segments_not_one": 7, "previously_scored_c2": 27,
                        "previously_inspected_example": 2, "included": 651}
    counts = Counter(LEVELS.index(row["level"]) + 1 for row in rows if row["reason"] == "included")
    if len(rows) != 2822 or reasons != expected_reasons or counts != EXPECTED_COUNTS:
        raise SystemExit(f"Selection differs from the frozen audit: {len(rows)}, {reasons}, {counts}")
    return rows, texts, workbook_sha256


def manifest_bytes(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def selected_ids(rows):
    return [row["id"] for row in rows if row["reason"] == "included"]


def prepare(rows, workbook_sha256):
    content = manifest_bytes(rows)
    if MANIFEST.exists():
        if MANIFEST.read_bytes() != content:
            raise SystemExit("Frozen ID manifest differs; do not overwrite it")
    else:
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_bytes(content)
    ids = selected_ids(rows)
    print(json.dumps({"manifest": str(MANIFEST.relative_to(ROOT)),
                      "manifest_sha256": sha256(content),
                      "selected_id_sha256": sha256(("\n".join(ids) + "\n").encode()),
                      "selected": len(ids), "workbook_sha256": workbook_sha256}, indent=2))


def metrics(truth, prediction):
    labels = [1, 2, 3, 4, 5]
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, prediction, labels=labels, average=None, zero_division=0
    )
    matrix = confusion_matrix(truth, prediction, labels=range(1, 7))
    per_level = {}
    for i, level in enumerate(labels):
        per_level[LEVELS[level - 1]] = {
            "count": int(support[i]), "predicted_count": int((prediction == level).sum()),
            "correct": int(matrix[i, i]), "precision": float(precision[i]),
            "recall": float(recall[i]), "f1": float(f1[i]),
        }
    far = int((np.abs(truth - prediction) >= 2).sum())
    return {"accuracy": float(accuracy_score(truth, prediction)),
            "mae": float(mean_absolute_error(truth, prediction)),
            "macro_f1": float(np.mean(f1)), "macro_f1_labels": list(LEVELS[:5]),
            "errors_2_or_more": far, "errors_2_or_more_rate": far / len(truth),
            "per_level": per_level}


def evaluate(rows, texts, workbook_sha256):
    if not MANIFEST.exists() or MANIFEST.read_bytes() != manifest_bytes(rows):
        raise SystemExit("Run prepare and freeze the unchanged ID manifest first")
    selection = json.loads(SELECTION_REPORT.read_text(encoding="utf-8"))
    model_record = json.loads(MODEL_REPORT.read_text(encoding="utf-8"))
    if selection["selected"] != SELECTED_NAME or selection["data_revision"] != CEFR_REVISION:
        raise SystemExit("Ridge selection report changed")
    if model_record["variant"] != SELECTED_NAME or model_record["data_revision"] != CEFR_REVISION:
        raise SystemExit("Selected model record changed")
    if list(CUTOFFS[PRIOR_NAME]) != [1.9, 2.5, 3.5, 4.5, 5.1]:
        raise SystemExit("Previous Ridge cutoffs changed")
    model_digest = sha256(MODEL_PATH.read_bytes())
    if model_digest != model_record["model_sha256"]:
        raise SystemExit("Selected model file changed")
    selected = joblib.load(MODEL_PATH)
    if (selected["config"] != model_record["config"]
            or selected["cutoffs"] != model_record["cutoffs"]
            or selected["train_id_sha256"] != selection["train_id_sha256"]):
        raise SystemExit("Selected model configuration changed")
    train, train_hash = load_part("train")
    if train_hash != selection["train_id_sha256"]:
        raise SystemExit("CEFR-SP train IDs changed")
    ids = selected_ids(rows)
    sentences = [texts[row_id] for row_id in ids]
    truth = np.asarray([LEVELS.index(row["level"]) + 1 for row in rows
                        if row["reason"] == "included"], dtype=int)
    with threadpool_limits(limits=1):
        previous, _, _, _ = fit_variant(PRIOR_NAME, train.text, train.level.to_numpy(), None)
        previous_features = hstack([previous["word"].transform(sentences),
                                    previous["char"].transform(sentences)], format="csr")
        previous_prediction = np.searchsorted(
            CUTOFFS[PRIOR_NAME], previous["model"].predict(previous_features), side="right"
        ) + 1
        selected_prediction = predict_bundle(selected, sentences)
    versions = {name: version(name) for name in
                ("scikit-learn", "numpy", "scipy", "pandas", "openpyxl", "joblib", "threadpoolctl")}
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "readme_revision": README_REVISION, "readme_workbook_sha256": workbook_sha256,
        "selection_manifest": str(MANIFEST.relative_to(ROOT)),
        "selection_manifest_sha256": sha256(MANIFEST.read_bytes()),
        "selected_id_sha256": sha256(("\n".join(ids) + "\n").encode()),
        "selection_reasons": dict(sorted(Counter(row["reason"] for row in rows).items())),
        "count": len(ids), "reference_labels": list(LEVELS[:5]), "c2_reference_count": 0,
        "cefr_train_revision": CEFR_REVISION, "cefr_train_id_sha256": train_hash,
        "cefr_test_used": False, "parameter_search": False,
        "previous": {"name": "current", "origin": "recreated in memory from fixed train-only configuration",
                     "config": {"family": "ridge", "alpha": 1.0,
                                "class_weight_power": 0.5, "word_ngrams": [1, 2],
                                "char_ngrams": [2, 5], "seed": 42},
                     "code_sha256": sha256((ROOT / "research/experiment_ridge_accuracy.py").read_bytes()),
                     "cutoffs": list(CUTOFFS[PRIOR_NAME]), "metrics": metrics(truth, previous_prediction)},
        "selected": {"name": SELECTED_NAME, "model_sha256": model_digest,
                     "config": selected["config"], "cutoffs": selected["cutoffs"],
                     "metrics": metrics(truth, selected_prediction)},
        "evaluation_code_sha256": sha256(Path(__file__).read_bytes()),
        "python": sys.version.split()[0], "versions": versions,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    LOCAL_PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    with LOCAL_PREDICTIONS.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("id", "reference", "previous", "selected"))
        writer.writerows((row_id, LEVELS[int(y) - 1], LEVELS[int(old) - 1], LEVELS[int(new) - 1])
                         for row_id, y, old, new in zip(ids, truth, previous_prediction, selected_prediction))
    print(json.dumps({"report": str(REPORT.relative_to(ROOT)),
                      "local_predictions": str(LOCAL_PREDICTIONS.relative_to(ROOT)),
                      "previous": report["previous"]["metrics"],
                      "selected": report["selected"]["metrics"]}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "evaluate"))
    args = parser.parse_args()
    rows, texts, workbook_sha256 = read_source()
    if args.step == "prepare":
        prepare(rows, workbook_sha256)
    else:
        evaluate(rows, texts, workbook_sha256)


if __name__ == "__main__":
    main()
