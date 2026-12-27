"""Зафиксировать групповые разделения до обучения новых моделей."""
import hashlib
import json
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from cefr import LEVELS
from research.evaluate_readmepp_residual import (README_ROOT, README_REVISION, REPORT,
                                        manifest_bytes, read_source)
from research.experiment_ridge_accuracy import group_near_duplicates, load_part
from scripts.train import ROOT, REVISION

OUT = ROOT / "runs/local/joint"
MANIFEST = OUT / "groups.csv"
SEED = 26012
# Каждый раздел ReadMe++ целиком назначается одной части; часть 0 отложена.
TOPICS = [
    ("Image Captions", "History", "Mathematics"),
    ("Video Captions", "Natural Sciences", "Geography", "Arts and Culture"),
    ("Open-domain", "Philosophy", "Health", "Finance"),
    ("Recipes", "Social Sciences", "Technology"),
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest_ids(frame):
    return sha(("\n".join(frame.id) + "\n").encode())


def normalized(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def readme_rows():
    records, _, hashes = read_source()
    frozen = json.loads(REPORT.read_text(encoding="utf-8"))
    if (sha(manifest_bytes(records)) != frozen["selection_manifest_sha256"]
            or hashes != frozen["readme_workbook_sha256"]):
        raise ValueError("ReadMe++ audit mismatch")
    books = {name: pd.read_excel(README_ROOT / "dataset/en" / name) for name in hashes}
    rows = []
    for row in records:
        if row["reason"] not in ("included", "previously_scored_c2", "previously_inspected_example"):
            continue
        item = books[row["file"]].iloc[row["row"] - 2]
        label = LEVELS.index(row["level"]) + 1
        if not isinstance(item.Sentence, str) or not item.Sentence.strip() or item.Rating != label:
            raise ValueError(row["id"])
        rows.append((row["id"], row["subdomain"], item.Sentence.strip(), label,
                     normalized(str(item.Paragraph)) if pd.notna(item.Paragraph) else ""))
    if len(rows) != 680:
        raise ValueError("Expected 680 audited sentences")
    return pd.DataFrame(rows, columns=["id", "source", "text", "level", "paragraph"])


def corpus():
    sp, checksum = load_part("train")
    study = json.loads((ROOT / "docs/results/ridge-accuracy.json").read_text(encoding="utf-8"))
    if checksum != study["train_id_sha256"]:
        raise ValueError("Wrong training IDs")
    sp["corpus"] = "SP"
    rm = readme_rows()
    rm["corpus"] = "RM"
    frame = pd.concat([sp, rm], ignore_index=True)
    if not frame.id.is_unique or not frame.level.isin(range(1, 7)).all():
        raise ValueError("Invalid IDs or labels")
    frame["key"] = frame.text.map(normalized)
    return frame


def grouped(frame):
    groups, audit = group_near_duplicates(frame.text)
    is_sp = frame.corpus.eq("SP").to_numpy()
    strata = frame.loc[is_sp, "level"]
    sp_groups = groups[is_sp]
    indices = np.flatnonzero(is_sp)
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    inner, hold = next(split.split(indices, strata, sp_groups))
    folds = np.full(len(frame), -1)
    folds[indices[hold]] = 0
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    for n, (_, valid) in enumerate(cv.split(inner, strata.iloc[inner], sp_groups[inner]), 1):
        folds[indices[inner[valid]]] = n
    for fold, topics in enumerate(TOPICS):
        folds[~is_sp & frame.source.isin(topics)] = fold
    result = frame[["id", "corpus", "source"]].copy()
    result["group"] = groups
    result["fold"] = folds
    if (folds < 0).any():
        raise ValueError("Unknown group")
    for key in (groups, frame.key, frame.paragraph.replace("", np.nan)):
        if result.groupby(key).fold.nunique().max() > 1:
            raise ValueError("Duplicate or common paragraph across folds")
    audit["exact_repetitions"] = int(frame.key.duplicated().sum())
    audit["conflicting_groups"] = int((frame.groupby(groups)["level"].nunique() > 1).sum())
    audit["cross_corpus_groups"] = int((frame.groupby(groups).corpus.nunique() > 1).sum())
    return result, audit


def load_split():
    frame = corpus()
    freeze = json.loads((OUT / "freeze.json").read_text(encoding="utf-8"))
    if sha(MANIFEST.read_bytes()) != freeze["manifest_sha256"]:
        raise ValueError("Split manifest changed")
    saved = pd.read_csv(MANIFEST)
    if not frame.id.equals(saved.id):
        raise ValueError("Corpus changed")
    frame["fold"] = saved.fold
    return frame, freeze


def prepare():
    frame = corpus()
    result, audit = grouped(frame)
    data = result.to_csv(index=False, lineterminator="\n").encode()
    report = {"cefr_revision": REVISION, "readme_revision": README_REVISION,
              "seed": SEED, "manifest_sha256": sha(data), "duplicates": audit,
              "independent": False, "parts": {}}
    for (name, fold), part in frame.groupby(["corpus", result.fold]):
        counts = np.bincount(part.level, minlength=7)[1:]
        if not counts.all():
            raise ValueError(f"{name} fold {fold} missing levels")
        report["parts"][f"{name}_{fold}"] = {"n": len(part), "counts": counts.tolist(),
                                             "id_sha256": digest_ids(part)}
    OUT.mkdir(parents=True, exist_ok=True)
    if MANIFEST.exists() and MANIFEST.read_bytes() != data:
        raise SystemExit("Existing split differs")
    MANIFEST.write_bytes(data)
    (OUT / "freeze.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    prepare()
