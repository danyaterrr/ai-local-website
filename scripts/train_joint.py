"""Групповая кросс-проверка и фиксация модели до оценки на отложенной части."""
import argparse
from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits

from cefr import JOINT_PATH as MODEL, predict_bundle
from scripts.evaluate import metrics
from research.experiment_ridge_accuracy import fit_variant
from scripts.joint_data import OUT, digest_ids, load_split, sha
from joint_features import decode, fit_features, transform
from joint_encoder import (REVISION as ENCODER_REVISION, load_cache, vector_digest,
                           verify_against_encoder)

BASE = "ridge_structure_1.7_5.3"
SPLIT = "f3c1415e25c05af15c863d6c26e721af59e80dac4f23d5189780926177680e36"


@dataclass(frozen=True)
class Recipe:
    mode: str
    rm_weight: float = 1.
    power: float = .5
    alpha: float = 1.
    method: str = "ridge"
    soften: float = 0.
    edge: float = .2
    logit_shift: float = 0.


RECIPES = {
    "pooled": Recipe("raw"),
    "normalized": Recipe("clean"),
    "weighted": Recipe("clean", 4),
    "relative": Recipe("relative", 4),
    "lexical": Recipe("rich"),
    "lexical_3": Recipe("rich", 3),
    "lexical_6": Recipe("rich", 6),
    "balanced": Recipe("rich", 10, .25),
    "regularized": Recipe("rich", 4, .5, 5),
    "soft": Recipe("rich", 3, soften=.2),
    "ordinal": Recipe("rich", 3, alpha=.5, method="ordinal"),
    "minilm": Recipe("rich", 3, method="encoder"),
    "minilm_reg": Recipe("rich", 5, alpha=4, method="encoder"),
    "style": Recipe("style", 3),
    "style_equal": Recipe("style", 6, 0., 4),
    "style_soft": Recipe("style", 4, .5, 3, soften=.15),
    "style_encoder": Recipe("style", 3, method="encoder"),
    "style_reg": Recipe("style", 6, alpha=4, method="encoder"),
    "style_aligned": Recipe("style", 5, .5, 3, "encoder", .15),
    "style_ordinal": Recipe("style", 4, alpha=.5, method="encoder_ordinal"),
    "style_ordinal_reg": Recipe("style", 8, alpha=2, method="encoder_ordinal"),
    "rich_aligned": Recipe("rich", 5, .5, 3, "encoder", .15),
    "rich_ordinal": Recipe("rich", 6, alpha=1, method="encoder_ordinal"),
    "rich_ordinal_balanced": Recipe("rich", 12, alpha=2, method="encoder_ordinal"),
}

# Смещение измеряется в логитах; используем те же пять обученных классификаторов.
for parent in ("style_ordinal", "style_ordinal_reg", "rich_ordinal", "rich_ordinal_balanced"):
    for offset in (.3, .6, .9):
        RECIPES[f"{parent}_{offset}"] = Recipe(**{**asdict(RECIPES[parent]), "logit_shift": offset})


def boundaries(shift):
    return [2 * shift, shift, shift, shift, 0.]


def report(frame, prediction):
    y = frame.level.to_numpy()
    result = {}
    for key in ("SP", "RM", *sorted(frame.source.unique())):
        column = "corpus" if key in ("SP", "RM") else "source"
        mask = frame[column].to_numpy() == key
        part = metrics(y[mask], prediction[mask])
        part["bias"] = float(np.mean(prediction[mask] - y[mask]))
        result[key] = part
    return result


def display(name, scores):
    print(name, *[f"{k} acc={v['accuracy']:.4f} mae={v['mae']:.4f} "
                  f"f1={v['macro_f1']:.4f} A1/C2={v['matrix'][0][0]}/{v['matrix'][5][5]}"
                  for k in ("SP", "RM") for v in [scores[k]]], flush=True)


def fit_head(frame, x, recipe):
    y = frame.level.to_numpy()
    rm = frame.corpus.to_numpy() == "RM"
    w = np.bincount(y)[y].astype(float) ** -recipe.power
    w[rm] *= recipe.rm_weight
    w /= w.mean()
    if recipe.method.endswith("ordinal"):
        heads = [LogisticRegression(alpha=recipe.alpha, max_iter=500, tol=.0005)
                 .fit(x, y > i, sample_weight=w) for i in range(1, 6)]
        return {"threshold_models": heads, "logit_cutoffs": boundaries(recipe.logit_shift)}
    # При разногласии в одну ступень уменьшаем верхнюю метку на выбранную величину.
    target = y.astype(float)
    if recipe.soften:
        disagree = frame.agreement.eq(False).to_numpy(dtype=bool, na_value=False)
        target[~rm & disagree] -= recipe.soften
    model = Ridge(alpha=recipe.alpha, solver="lsqr").fit(x, target, sample_weight=w)
    cuts = [1.5 + recipe.edge, 2.5, 3.5, 4.5, 5.5 - recipe.edge]
    return {"model": model, "cutoffs": cuts}


def rank(scores, base):
    # Проверяем оба корпуса, затем повышаем точность на менее успешном.
    parts = [scores[k] for k in ("SP", "RM")]
    for k, s in zip(("SP", "RM"), parts):
        b = base[k]
        if (s["accuracy"] < b["accuracy"] - .015 or s["mae"] > b["mae"] + .02
                or s["large_error_rate"] > b["large_error_rate"] + .01
                or s["macro_f1"] < b["macro_f1"] - .025
                or any(not s["by_level"][level]["predicted_n"] for level in ("A1", "C2"))):
            return None
    return (min(s["accuracy"] for s in parts), -sum(s["mae"] for s in parts),
            sum(s["macro_f1"] for s in parts))


def baseline(fit, valid):
    sp = fit[fit.corpus == "SP"]
    bundle, prediction, _, _ = fit_variant(BASE, sp.text, sp.level.to_numpy(), valid.text)
    bundle.update(config={"family": "ridge_structure"}, cutoffs=[1.7, 2.5, 3.5, 4.5, 5.3])
    np.testing.assert_array_equal(prediction, predict_bundle(bundle, valid.text))
    return prediction


def train_cv(data, vectors):
    predictions = {name: np.zeros(len(data), dtype=int) for name in (BASE, *RECIPES)}
    for fold in (1, 2, 3):
        valid = data.fold.to_numpy() == fold
        fit, test = data[~valid], data[valid]
        predictions[BASE][valid] = baseline(fit, test)
        for mode in dict.fromkeys(r.mode for r in RECIPES.values()):
            print(f"Fold {fold}: {mode}", flush=True)
            features, x = fit_features(fit.text, mode)
            z = transform(features, test.text)
            ordinal = {}
            for name, recipe in RECIPES.items():
                if recipe.mode != mode:
                    continue
                a, b = x, z
                if recipe.method.startswith("encoder"):
                    a = hstack([x, vectors[~valid]], format="csr")
                    b = hstack([z, vectors[valid]], format="csr")
                if recipe.logit_shift:
                    parent = name.rsplit("_", 1)[0]
                    head = dict(ordinal[parent], logit_cutoffs=boundaries(recipe.logit_shift))
                else:
                    head = fit_head(fit, a, recipe)
                    if "threshold_models" in head:
                        ordinal[name] = head
                predictions[name][valid] = decode(head, b)
    scores = {}
    for name, pred in predictions.items():
        if not np.isin(pred, range(1, 7)).all():
            raise ValueError("Incomplete CV")
        scores[name] = report(data, pred)
        display(name, scores[name])
    return scores


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def data_for_run():
    frame, frozen = load_split()
    if frozen["manifest_sha256"] != SPLIT:
        raise ValueError("Expected fixed split")
    return frame[frame.fold != 0].reset_index(drop=True), frame[frame.fold == 0].reset_index(drop=True)


def embeddings(data):
    return load_cache(OUT / "normalized-encoder.npz", data)


def ensure_cv_cache(cv, vectors):
    if cv.get("encoder_cache_sha256") != vector_digest(vectors):
        raise ValueError("CV report has a different or unverifiable MiniLM cache; "
                         "rerun `python -m scripts.train_joint cv`")


def select():
    data, _ = data_for_run()
    vectors = embeddings(data)
    scores = train_cv(data, vectors)
    eligible = {name: key for name in RECIPES if (key := rank(scores[name], scores[BASE]))}
    selected = max(eligible, key=eligible.get) if eligible else None
    save("cv.json", {"split": SPLIT, "encoder_cache_sha256": vector_digest(vectors),
                     "scores": scores, "eligible": eligible,
                     "selected": selected, "recipes": {k: asdict(r) for k, r in RECIPES.items()}})
    print("Selected:", selected, flush=True)


def fit():
    data, _ = data_for_run()
    cv = json.loads((OUT / "cv.json").read_text(encoding="utf-8"))
    name = cv["selected"]
    if not name or cv["split"] != SPLIT or cv["recipes"][name] != asdict(RECIPES[name]):
        raise ValueError("No matching selected recipe")
    vectors = embeddings(data)
    ensure_cv_cache(cv, vectors)
    recipe = RECIPES[name]
    bundle, x = fit_features(data.text, recipe.mode)
    if recipe.method.startswith("encoder"):
        from joint_encoder import encoder, pack
        files = pack(encoder())
        verify_against_encoder(data, vectors, files)
        x = hstack([x, vectors], format="csr")
        bundle["encoder"] = files
    bundle.update(fit_head(data, x, recipe))
    bundle["config"] = {"family": "joint", "variant": name, "recipe": asdict(recipe),
                        "manifest_sha256": SPLIT, "train_ids": digest_ids(data)}
    sample = ["Yes!", "I waited.", "I waited ."]
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=MODEL.parent) as temp:
        staged = Path(temp) / MODEL.name
        joblib.dump(bundle, staged, compress=3)
        restored = joblib.load(staged)
        pred = predict_bundle(restored, sample)
        if pred[1] != pred[2] or not np.isin(pred, range(1, 7)).all():
            raise ValueError("Round-trip or punctuation check failed")
        np.testing.assert_array_equal(decode(bundle, x[:8]), predict_bundle(restored, data.text.iloc[:8]))
        digest = sha(staged.read_bytes())
        staged.replace(MODEL)
    packages = ("scikit-learn", "numpy", "pandas", "joblib", "scipy", "threadpoolctl",
                "wordfreq", "openpyxl", "torch", "transformers", "tokenizers")
    metadata = {"config": bundle["config"], "python": sys.version.split()[0],
                "versions": {p: version(p) for p in packages}, "model_sha256": digest,
                "cv_sha256": sha((OUT / "cv.json").read_bytes()),
                "encoder_revision": ENCODER_REVISION if "encoder" in bundle else None}
    save("model.json", metadata)
    print(json.dumps(metadata, indent=2))


def evaluate_holdout():
    data, control = data_for_run()
    metadata = json.loads((OUT / "model.json").read_text(encoding="utf-8"))
    if (sha(MODEL.read_bytes()) != metadata["model_sha256"]
            or metadata["cv_sha256"] != sha((OUT / "cv.json").read_bytes())
            or metadata["config"]["train_ids"] != digest_ids(data)):
        raise ValueError("Fitted model, data or CV report changed")
    bundle = joblib.load(MODEL)
    if bundle["config"] != metadata["config"]:
        raise ValueError("Model configuration mismatch")
    scores = {}
    predictions = {BASE: baseline(data, control),
                   bundle["config"]["variant"]: predict_bundle(bundle, control.text)}
    for name, pred in predictions.items():
        scores[name] = report(control, pred)
        display(name, scores[name])
    control[["id", "corpus", "level"]].assign(**predictions).to_csv(OUT / "predictions.csv", index=False)
    save("holdout.json", {"independent": False, "model": metadata, "scores": scores})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("cv", "fit", "holdout"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        {"cv": select, "fit": fit, "holdout": evaluate_holdout}[args.step]()
