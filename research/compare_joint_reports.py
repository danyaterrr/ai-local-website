"""Compare two local joint-model prediction reports on identical held-out rows."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluate import metrics


def read_report(path, column):
    frame = pd.read_csv(path, dtype={"id": str})
    needed = {"id", "level", column}
    if not needed.issubset(frame.columns):
        raise ValueError(f"{path}: missing columns {sorted(needed - set(frame.columns))}")
    if frame.id.isna().any() or frame.id.str.strip().eq("").any() or frame.id.duplicated().any():
        raise ValueError(f"{path}: empty or duplicate IDs")
    if "corpus" not in frame:
        # Reports produced before the corpus column was added retain source paths in IDs.
        frame["corpus"] = frame.id.map(
            lambda value: "SP" if "\tCEFR-SP/" in value else
            "RM" if ".xlsx:" in value else "unknown"
        )
    if not frame.corpus.isin(("SP", "RM")).all():
        raise ValueError(f"{path}: unknown corpus")
    for field in ("level", column):
        values = pd.to_numeric(frame[field], errors="coerce")
        if not values.isin(range(1, 7)).all():
            raise ValueError(f"{path}: invalid CEFR values in {field}")
        frame[field] = values.astype(int)
    return frame.set_index("id")[["corpus", "level", column]]


def compare(old_path, new_path, old_column, new_column):
    old = read_report(old_path, old_column)
    new = read_report(new_path, new_column)
    if set(old.index) != set(new.index):
        raise ValueError("Control IDs differ")
    old = old.sort_index()
    new = new.sort_index()
    if not old.level.equals(new.level) or not old.corpus.equals(new.corpus):
        raise ValueError("Control labels or corpora differ")

    result = {"old_column": old_column, "new_column": new_column, "corpora": {},
              "review_needed": False}
    for corpus in ("SP", "RM"):
        mask = old.corpus.eq(corpus).to_numpy()
        if not mask.any():
            raise ValueError(f"Missing control rows for {corpus}")
        truth = old.level.to_numpy()[mask]
        before = metrics(truth, old[old_column].to_numpy()[mask])
        after = metrics(truth, new[new_column].to_numpy()[mask])
        fields = ("accuracy", "mae", "macro_f1", "qwk", "large_error_n",
                  "large_error_rate")
        delta = {key: after[key] - before[key] if before[key] is not None and
                 after[key] is not None else None for key in fields}
        recall = {}
        for level in ("A1", "C2"):
            a = before["by_level"].get(level)
            b = after["by_level"].get(level)
            available = a is not None and b is not None
            recall[level] = {"available": available, "n": a["n"] if a else 0,
                             "old": a["recall"] if a else None,
                             "new": b["recall"] if b else None,
                             "delta": b["recall"] - a["recall"] if available else None}
        # Missing reference examples cannot establish recall, even with no metric decline.
        missing_recall = any(not item["available"] for item in recall.values())
        needs_review = (missing_recall or delta["accuracy"] < 0 or delta["mae"] > 0 or
                        delta["macro_f1"] < 0 or delta["large_error_n"] > 0 or
                        (delta["qwk"] is not None and delta["qwk"] < 0) or
                        any(item["delta"] is not None and item["delta"] < 0
                            for item in recall.values()))
        result["corpora"][corpus] = {"n": len(truth), "old": before, "new": after,
                                      "delta": delta, "recall": recall,
                                      "review_needed": bool(needs_review)}
        result["review_needed"] |= bool(needs_review)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path, help="Earlier predictions.csv")
    parser.add_argument("new", type=Path, help="Later predictions.csv")
    parser.add_argument("--old-column", required=True)
    parser.add_argument("--new-column", required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.old, args.new, args.old_column, args.new_column),
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
