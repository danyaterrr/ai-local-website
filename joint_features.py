"""Признаки текста, общие для эксперимента и обоих режимов приложения."""
import re
import unicodedata
from functools import lru_cache

import numpy as np
from scipy.sparse import hstack
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from cefr import structural_features


def normalize(text):
    text = unicodedata.normalize("NFKC", text).replace("’", "'")
    text = re.sub(r"\s+([.,;:?!%)\]])", r"\1", text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    text = re.sub(r"(?i)\s+(n't|'(?:s|d|ve|re|m|ll))\b", r"\1", text)
    return " ".join(text.split())


@lru_cache(maxsize=60000)
def frequency(word):
    from wordfreq import zipf_frequency
    return zipf_frequency(word, "en")


LINKERS = set("although since because unless which whereas that whether whose whilst despite "
              "however therefore nevertheless consequently provided though whenever".split())


def lexical(sentence):
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", sentence)
    tokens = [w.lower() for w in words]
    n = max(1, len(tokens))
    z = [frequency(w) for w in tokens] or [0.]
    mean = sum(z) / n
    return [
        mean, min(z), sum((v - mean)**2 for v in z) / n,
        *(sum(v < limit for v in z) / n for limit in (3, 4, 5, 6)),
        sum(len(w) >= 7 for w in tokens) / n,
        sum(w.istitle() for w in words[1:]) / n,
        sum(w in LINKERS for w in tokens) / n,
        sum(w.endswith(("ing", "ed")) for w in tokens) / n,
        sum(w.endswith(("tion", "ment", "ity", "ism", "ness")) for w in tokens) / n,
        sum(w in ("i", "we", "you", "he", "she", "my", "your") for w in tokens) / n,
        sum(c in "!?-" for c in sentence) / n,
    ]


def inputs(texts, mode):
    if mode == "raw":
        return list(texts)
    return [normalize(s) for s in texts]


def style(text):
    """Пороги длины и поверхностные признаки грамматики без ID корпуса и темы."""
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)
    tokens = [w.lower() for w in words]
    n = max(1, len(tokens))
    z = [frequency(w) for i, w in enumerate(tokens) if not i or not words[i].istitle()]
    finite = sum(w in {"is", "are", "was", "were", "am", "be", "has", "have", "had",
                        "do", "did", "does", "can", "may", "will", "would", "should",
                        "could", "must", "might", "shall"} for w in tokens)
    ing = sum(w.endswith("ing") for w in tokens)
    past = sum(w.endswith("ed") for w in tokens)
    return [
        *(max(n - limit, 0) for limit in (6, 12, 16, 20, 25, 32)),
        len(words) / max(1, len(text)), int(text.endswith("?")),
        sum(w.istitle() for w in words[1:]), sum(w.isupper() for w in words),
        sum(c in '()"' for c in text), finite, ing, past,
        int(not finite and not past), int(ing and not past and not finite),
        int(tokens[:1] in (["a"], ["an"])), int(tokens[:1] == ["the"]),
        *(sum(v < limit for v in z) for limit in (3, 4, 5)),
        sum(max(0., 5 - v) for v in z) / max(1, len(z)),
        sum(w in LINKERS for w in tokens),
        sum(w in {"in", "at", "on", "of", "over", "to", "with", "by"} for w in tokens),
        sum(len(w) >= 8 for w in tokens),
    ]


def numeric(sentences, mode):
    base = structural_features(sentences)
    if mode in ("raw", "clean"):
        return base
    extra = np.array([lexical(s) for s in sentences])
    if mode == "style":
        extra = np.hstack([extra, np.array([style(s) for s in sentences])])
    if mode == "relative":
        count = np.maximum(1, np.expm1(base[:, :1]))
        return np.hstack([base[:, 1:3], base[:, 3:] / count, extra])
    return np.hstack([base, extra])


def fit_features(texts, mode):
    word = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", min_df=2)
    char = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3,
                           max_features=150000, sublinear_tf=True)
    sentences = inputs(texts, mode)
    scaler = StandardScaler()
    features = hstack([word.fit_transform(sentences), char.fit_transform(sentences),
                       .25 * scaler.fit_transform(numeric(sentences, mode))], format="csr")
    return dict(word=word, char=char, scaler=scaler, mode=mode), features


def transform(bundle, texts):
    mode = bundle["mode"]
    sentences = inputs(texts, mode)
    return hstack([bundle["word"].transform(sentences), bundle["char"].transform(sentences),
                   .25 * bundle["scaler"].transform(numeric(sentences, mode))], format="csr")


def decode(bundle, x):
    if "threshold_models" in bundle:
        logits = np.column_stack([m.decision_function(x) for m in bundle["threshold_models"]])
        if not np.isfinite(logits).all():
            raise ValueError("Non-finite level")
        return 1 + (logits > bundle["logit_cutoffs"]).sum(axis=1)
    raw = bundle["model"].predict(x)
    if not np.isfinite(raw).all():
        raise ValueError("Non-finite level")
    return np.searchsorted(bundle["cutoffs"], raw, side="right") + 1


def boundary_ranges(logits, cutoffs, max_gap=0.10):
    """Показывать близкие соседние уровни без изменения одиночного прогноза модели."""
    logits = np.asarray(logits, dtype=float)
    if logits.ndim != 2 or logits.shape[1] != 5 or not np.isfinite(logits).all():
        raise ValueError("Invalid ordinal logits")
    adjusted = logits - np.asarray(cutoffs)
    levels = 1 + (adjusted > 0).sum(axis=1)
    cumulative = np.sort(expit(adjusted), axis=1)[:, ::-1]
    probabilities = -np.diff(np.column_stack([
        np.ones(len(logits)), cumulative, np.zeros(len(logits))]), axis=1)
    result = []
    for level, scores in zip(levels, probabilities, strict=True):
        best = np.argsort(-scores, kind="stable")[:2]
        low, high = sorted(best + 1)
        # Диапазон должен состоять из соседних уровней и включать исходный прогноз.
        near = (high == low + 1 and level in (low, high)
                and abs(scores[best[0]] - scores[best[1]]) <= max_gap + 1e-12
                and scores[best].sum() >= .5 - 1e-12)
        result.append((int(low), int(high)) if near else (int(level), int(level)))
    return result


def predict(bundle, texts, with_ranges=False, with_details=False):
    texts = list(texts)
    x = transform(bundle, texts)
    if "encoder" in bundle:
        from joint_encoder import encode, restore
        if isinstance(bundle["encoder"], dict):
            bundle["encoder"] = restore(bundle["encoder"])
        x = hstack([x, encode(bundle["encoder"], texts)], format="csr")
    if with_ranges or with_details:
        logits = np.column_stack([m.decision_function(x) for m in bundle["threshold_models"]])
        ranges = boundary_ranges(logits, bundle["logit_cutoffs"])
        if with_details:
            return 1 + (logits > bundle["logit_cutoffs"]).sum(axis=1), ranges
        return ranges
    return decode(bundle, x)
