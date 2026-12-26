"""Prespecified, group-aware train CV; one descriptive dev comparison after selection.

Run only against the pinned CEFR-SP train and dev files. Never reads test or
writes models/local. The matching protocol is docs/RIDGE_ACCURACY_STUDY.md.
"""

import hashlib
import json
import platform
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import resource
except ImportError:  # The training path must also import on Windows.
    resource = None

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from cefr import structural_features as structural
from research.experiment_ridge_boundaries import metrics
from scripts.train import CORPUS, EXCLUSIONS, REVISION, ROOT

SEED = 42
CURRENT_CUTOFFS = (1.9, 2.5, 3.5, 4.5, 5.1)
PLAIN_CUTOFFS = (1.5, 2.5, 3.5, 4.5, 5.5)
NAMES = ("current", "plain", "ridge_alpha_0.1", "ridge_equal_weight", "ridge_structure", "linear_svm",
         "ridge_structure_1.9_5.1", "ridge_structure_1.8_5.2",
         "ridge_structure_1.7_5.3", "ridge_structure_1.6_5.4")
CUTOFFS = {
    "current": CURRENT_CUTOFFS,
    "ridge_structure_1.9_5.1": (1.9, 2.5, 3.5, 4.5, 5.1),
    "ridge_structure_1.8_5.2": (1.8, 2.5, 3.5, 4.5, 5.2),
    "ridge_structure_1.7_5.3": (1.7, 2.5, 3.5, 4.5, 5.3),
    "ridge_structure_1.6_5.4": (1.6, 2.5, 3.5, 4.5, 5.4),
}
WORDS = re.compile(r"\w+", re.UNICODE)


def load_part(part):
    if part not in ("train", "dev"):
        raise ValueError("Only train and dev are permitted")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CORPUS, text=True).strip()
    if revision != REVISION:
        raise SystemExit(f"Expected CEFR-SP revision {REVISION}; found {revision}")
    digest = hashlib.sha256()
    rows = []
    for source, filename in (("SCoRE", "SCoRE"), ("Wiki-Auto", "Wikiauto")):
        path = f"CEFR-SP/{source}/CEFR-SP_{filename}_{part}.txt"
        content = subprocess.check_output(["git", "show", f"{REVISION}:{path}"],
                                          cwd=CORPUS, text=True, encoding="utf-8")
        for number, line in enumerate(content.splitlines(), 1):
            if number in EXCLUSIONS[f"{source}/{part}"]:
                continue
            sentence, first, second = line.split("\t")
            if (len(first) != 1 or first not in "123456"
                    or len(second) != 1 or second not in "123456" or not sentence.strip()):
                raise ValueError(f"Invalid source row: {path}:{number}")
            row_id = f"{REVISION}\t{path}\t{number}"
            digest.update(f"{row_id}\n".encode())
            rows.append((row_id, source, sentence.strip(), max(int(first), int(second)), first == second))
    expected = {"train": 7165, "dev": 1364}
    if len(rows) != expected[part]:
        raise SystemExit(f"Unexpected {part} size")
    return pd.DataFrame(rows, columns=["id", "source", "text", "level", "agreement"]), digest.hexdigest()


def group_near_duplicates(texts):
    """Connected components for exact Jaccard >= .85 on Unicode word sets."""
    tokens = [set(WORDS.findall(unicodedata.normalize("NFKC", t).casefold())) for t in texts]
    postings = defaultdict(list)
    for index, words in enumerate(tokens):
        for word in words:
            postings[word].append(index)
    parent = list(range(len(tokens)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    pair_count = 0
    for left, words in enumerate(tokens):
        overlap = Counter()
        for word in words:
            for right in postings[word]:
                if right > left and 0.85 * max(len(words), len(tokens[right])) <= min(len(words), len(tokens[right])):
                    overlap[right] += 1
        for right, shared in overlap.items():
            if shared / (len(words) + len(tokens[right]) - shared) >= 0.85:
                pair_count += 1
                parent[find(right)] = find(left)
    groups = np.array([find(i) for i in range(len(texts))])
    sizes = Counter(groups)
    return groups, {"pairs": pair_count, "groups": len(sizes),
                    "rows_in_nontrivial_groups": sum(size for size in sizes.values() if size > 1),
                    "largest_group": max(sizes.values())}


def fit_variant(name, train_text, y, other_text):
    start = time.perf_counter()
    word = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", min_df=2)
    char = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3,
                           max_features=150000, sublinear_tf=True)
    x = hstack([word.fit_transform(train_text), char.fit_transform(train_text)], format="csr")
    scaler = None
    if name.startswith("ridge_structure"):
        scaler = StandardScaler()
        extra_train = 0.25 * scaler.fit_transform(structural(train_text))
        x = hstack([x, extra_train], format="csr")
    if name == "linear_svm":
        model = LinearSVC(C=1.0, dual=True, class_weight="balanced", max_iter=3000,
                          random_state=SEED).fit(x, y)
    else:
        power = 0 if name == "ridge_equal_weight" else 0.5
        weights = np.bincount(y)[y].astype(float) ** -power
        weights /= weights.mean()
        alpha = 0.1 if name == "ridge_alpha_0.1" else 1.0
        model = Ridge(alpha=alpha, solver="lsqr").fit(x, y, sample_weight=weights)
    train_seconds = time.perf_counter() - start
    bundle = {"word": word, "char": char, "scaler": scaler, "model": model, "name": name}
    if other_text is None:
        return bundle, None, train_seconds, None
    start = time.perf_counter()
    other = hstack([word.transform(other_text), char.transform(other_text)], format="csr")
    if scaler is not None:
        extra_other = 0.25 * scaler.transform(structural(other_text))
        other = hstack([other, extra_other], format="csr")
    if name == "linear_svm":
        prediction = model.predict(other)
    else:
        cutoffs = CUTOFFS.get(name, PLAIN_CUTOFFS)
        prediction = np.searchsorted(cutoffs, model.predict(other), side="right") + 1
    predict_seconds = time.perf_counter() - start
    return bundle, prediction, train_seconds, predict_seconds


def peak_rss_mib():
    if resource is None:
        return None
    maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return maximum / (1048576 if platform.system() == "Darwin" else 1024)


def summarize(y, prediction):
    result = metrics(y, prediction)
    confusion = confusion_matrix(y, prediction, labels=range(1, 7))
    result["confusion"] = confusion.tolist()
    result["errors_2_rate"] = result["errors_2_or_more"] / len(y)
    result["false_a1"] = int(confusion[:, 0].sum() - confusion[0, 0])
    result["false_c2"] = int(confusion[:, 5].sum() - confusion[5, 5])
    result["missed_a1"] = int(confusion[0].sum() - confusion[0, 0])
    result["missed_c2"] = int(confusion[5].sum() - confusion[5, 5])
    return result


def qualifies(candidate, current):
    if candidate["mae"] > current["mae"] + 0.02 or candidate["qwk"] < current["qwk"] - 0.02:
        return False
    if (candidate["macro_f1"] < current["macro_f1"] - 0.02
            or candidate["errors_2_rate"] > current["errors_2_rate"] + 0.005):
        return False
    for index in (0, 5):
        if (candidate["recall"][index] < current["recall"][index] - 0.10
                or candidate["precision"][index] < current["precision"][index] - 0.02):
            return False
    if any(candidate["recall"][i] < current["recall"][i] - 0.05 for i in range(1, 5)):
        return False
    return candidate["false_a1"] <= current["false_a1"] and candidate["false_c2"] <= current["false_c2"]


def error_slices(frame, prediction):
    y = frame.level.to_numpy()
    length = np.array([len(WORDS.findall(text)) for text in frame.text])
    slices = {}
    for label, mask in (("short_lt10", length < 10), ("medium_10_19", (length >= 10) & (length < 20)),
                        ("long_ge20", length >= 20)):
        slices[label] = {"count": int(mask.sum()), "accuracy": float((y[mask] == prediction[mask]).mean())}
    for source in sorted(frame.source.unique()):
        mask = frame.source.to_numpy() == source
        slices[source] = {"count": int(mask.sum()), "accuracy": float((y[mask] == prediction[mask]).mean())}
    return slices


def main():
    train, train_hash = load_part("train")
    groups, group_summary = group_near_duplicates(train.text)
    y = train.level.to_numpy()
    folds = list(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
                 .split(train.text, y, groups))
    for fit, valid in folds:
        assert not set(groups[fit]) & set(groups[valid])
    cv_predictions = {name: np.empty(len(train), dtype=int) for name in NAMES}
    timings = {name: [] for name in NAMES}
    fold_summary = []
    with threadpool_limits(limits=1):
        for number, (fit, valid) in enumerate(folds, 1):
            fold_summary.append({"fold": number, "size": len(valid),
                                 "levels": np.bincount(y[valid], minlength=7)[1:].tolist(),
                                 "groups_disjoint": True})
            for name in NAMES:
                _, prediction, training, predicting = fit_variant(
                    name, train.text.iloc[fit], y[fit], train.text.iloc[valid])
                cv_predictions[name][valid] = prediction
                timings[name].append({"train_seconds": training, "predict_seconds": predicting,
                                      "predict_rows": len(valid), "process_peak_rss_mib": peak_rss_mib()})
            print(f"Group-aware fold {number}/4 complete", flush=True)

    cv = {name: summarize(y, cv_predictions[name]) for name in NAMES}
    allowed = [name for name in NAMES if qualifies(cv[name], cv["current"])]
    selected = max(allowed, key=lambda name: (cv[name]["accuracy"], -cv[name]["mae"],
                   cv[name]["macro_f1"], -NAMES.index(name)))
    print(f"Selected on train CV: {selected}", flush=True)
    # Only now open dev. No model or parameter is changed based on its results.
    dev, dev_hash = load_part("dev")
    dev_results = {}
    final_resources = {}
    with threadpool_limits(limits=1):
        for name in dict.fromkeys(("current", selected)):
            bundle, prediction, training, predicting = fit_variant(
                name, train.text, y, dev.text)
            dev_results[name] = summarize(dev.level.to_numpy(), prediction)
            with TemporaryDirectory() as temporary:
                path = Path(temporary) / "candidate.joblib"
                joblib.dump(bundle, path, compress=3)
                artifact_mib = path.stat().st_size / 1048576
            final_resources[name] = {"train_seconds": training, "predict_seconds": predicting,
                                     "predict_rows": len(dev), "process_peak_rss_mib": peak_rss_mib(),
                                     "artifact_mib": artifact_mib}

    report = {"created_at": datetime.now(timezone.utc).isoformat(), "seed": SEED,
              "python": sys.version.split()[0], "data_revision": REVISION,
              "train_id_sha256": train_hash, "dev_id_sha256": dev_hash, "test_used": False,
              "grouping": group_summary, "folds": fold_summary,
              "variants": list(NAMES), "criterion": "docs/RIDGE_ACCURACY_STUDY.md",
              "cv": cv, "cv_timings": timings, "selected": selected,
              "cv_accuracy_gain": cv[selected]["accuracy"] - cv["current"]["accuracy"],
              "cv_error_slices_current": error_slices(train, cv_predictions["current"]),
              "dev": dev_results, "final_resources": final_resources,
              "versions": {name: version(name) for name in
                           ("scikit-learn", "numpy", "scipy", "pandas", "joblib", "threadpoolctl")}}
    target = ROOT / "runs/local/ridge-accuracy.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"selected": selected, "grouping": group_summary, "cv": cv,
                      "dev": dev_results, "resources": final_resources}, indent=2))


if __name__ == "__main__":
    main()
