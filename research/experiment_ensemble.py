"""Пилотный ансамбль замороженного трансформера и CatBoost на CEFR-SP."""

import hashlib
import json
import re
import time
from importlib.metadata import version

import numpy as np
import torch
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, mean_absolute_error, recall_score
from threadpoolctl import threadpool_limits
from transformers import AutoModel, AutoTokenizer

from scripts.train import ROOT, WORDS, load_data

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def text_features(texts):
    features = []
    for text in texts:
        words = WORDS.findall(text)
        lengths = [len(word) for word in words]
        features.append([
            len(words), len(text), np.mean(lengths) if lengths else 0,
            max(lengths, default=0), sum(n >= 7 for n in lengths),
            len(set(word.casefold() for word in words)) / max(len(words), 1),
            len(re.findall(r"[,;:!?]", text)),
        ])
    return np.asarray(features, dtype=np.float32)


def encode(texts, tokenizer, model):
    vectors = []
    with torch.inference_mode():
        for offset in range(0, len(texts), 32):
            batch = tokenizer(texts[offset:offset + 32], padding=True, truncation=True,
                              max_length=128, return_tensors="pt")
            output = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            vectors.append(((output * mask).sum(1) / mask.sum(1).clamp(min=1)).numpy())
            if offset % 1024 == 0:
                print(f"Трансформер: {offset}/{len(texts)}", flush=True)
    return np.vstack(vectors)


def evaluate(truth, predicted):
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "mae": float(mean_absolute_error(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=range(1, 7), average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(truth, predicted, labels=range(1, 7), weights="quadratic")),
        "recall": recall_score(truth, predicted, labels=range(1, 7), average=None, zero_division=0).tolist(),
    }


def main():
    parts = load_data()
    train, dev = parts["train"], parts["dev"]
    y = train.level.to_numpy()
    truth = dev.level.to_numpy()
    started = time.monotonic()
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    transformer = AutoModel.from_pretrained(MODEL, revision=REVISION).eval()
    embeddings = encode(train.text.tolist(), tokenizer, transformer)
    dev_embeddings = encode(dev.text.tolist(), tokenizer, transformer)
    with threadpool_limits(limits=1):
        linear = LogisticRegression(alpha=1, max_iter=2000).fit(embeddings, y)
        boost = CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05,
                                   loss_function="MultiClass", verbose=False, random_seed=42,
                                   thread_count=1, allow_writing_files=False).fit(text_features(train.text), y)
        p_transformer = linear.predict_proba(dev_embeddings)
        p_boost = boost.predict_proba(text_features(dev.text))
    records = {}
    for name, probabilities in (
        ("transformer", p_transformer), ("boost", p_boost),
        ("ensemble_equal", (p_transformer + p_boost) / 2),
    ):
        records[name] = evaluate(truth, 1 + np.argmax(probabilities, axis=1))
    result = {
        "model": MODEL, "revision": REVISION, "split": "dev", "train": len(train), "dev": len(dev),
        "weights": "equal", "max_tokens": 128, "seconds": time.monotonic() - started,
        "versions": {p: version(p) for p in ("torch", "transformers", "catboost")},
        "results": records,
        "input_sha256": hashlib.sha256("\n".join(train.id).encode()).hexdigest(),
    }
    out = ROOT / "runs/local/ensemble.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
