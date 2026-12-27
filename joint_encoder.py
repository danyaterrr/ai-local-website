"""Замороженная MiniLM: приложение восстанавливает веса и токенизатор локально."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
from joint_features import normalize

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
# Повышать версию при изменении нормализации текста, токенизации, усреднения или нормировки вектора.
ENCODING_VERSION = 1
VECTOR_SIZE = 384


def text_digest(sentences):
    digest = hashlib.sha256()
    for sentence in sentences:
        value = normalize(sentence).encode("utf-8")
        digest.update(len(value).to_bytes(8, "big"))
        digest.update(value)
    return digest.hexdigest()


def vector_digest(vectors):
    return hashlib.sha256(np.ascontiguousarray(vectors).tobytes()).hexdigest()


def check_vectors(vectors, count):
    if (vectors.dtype != np.float32 or vectors.shape != (count, VECTOR_SIZE)
            or not np.isfinite(vectors).all()):
        raise ValueError("invalid vector dtype, shape or values")


def save_cache(path, frame, vectors):
    from scripts.joint_data import digest_ids

    check_vectors(vectors, len(frame))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        np.savez(staged, ids=digest_ids(frame), model=MODEL, revision=REVISION,
                 encoding_version=ENCODING_VERSION, text_sha256=text_digest(frame.text),
                 x_sha256=vector_digest(vectors), x=vectors)
        staged.replace(path)


def load_cache(path, frame):
    from scripts.joint_data import digest_ids

    try:
        with np.load(path, allow_pickle=False) as cached:
            required = {"ids", "model", "revision", "encoding_version", "text_sha256",
                        "x_sha256", "x"}
            if not required.issubset(cached.files):
                raise ValueError("old or incomplete cache format")
            if (cached["ids"].item() != digest_ids(frame)
                    or cached["model"].item() != MODEL
                    or cached["revision"].item() != REVISION
                    or cached["encoding_version"].item() != ENCODING_VERSION
                    or cached["text_sha256"].item() != text_digest(frame.text)):
                raise ValueError("input data or encoder version mismatch")
            vectors = cached["x"]
            check_vectors(vectors, len(frame))
            if cached["x_sha256"].item() != vector_digest(vectors):
                raise ValueError("vector checksum mismatch")
            return vectors
    except (OSError, ValueError, KeyError, EOFError, BadZipFile) as exc:
        raise ValueError(f"MiniLM cache cannot be verified ({exc}); "
                         "regenerate it with `python joint_encoder.py`") from exc


def verify_against_encoder(frame, vectors, files):
    # Проверяем каждую обучающую строку тем же энкодером, который войдёт в модель.
    actual = encode(restore(files), frame.text)
    check_vectors(actual, len(frame))
    try:
        np.testing.assert_allclose(vectors, actual, rtol=1e-5, atol=1e-6)
    except AssertionError as exc:
        raise ValueError("MiniLM cache differs from the packed encoder; "
                         "regenerate it with `python joint_encoder.py`") from exc


def encoder():
    from transformers import AutoModel, AutoTokenizer
    import torch

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION).eval()
    return tokenizer, model


def pack(pair):
    with TemporaryDirectory() as folder:
        for component in pair:
            component.save_pretrained(folder)
        return {p.name: p.read_bytes() for p in Path(folder).iterdir() if p.is_file()}


def restore(files):
    from transformers import AutoModel, AutoTokenizer

    with TemporaryDirectory() as folder:
        for name, content in files.items():
            if Path(name).name != name:
                raise ValueError("Invalid encoder file")
            (Path(folder) / name).write_bytes(content)
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        model = AutoModel.from_pretrained(folder, local_files_only=True, disable_mmap=True).eval()
    return tokenizer, model


def encode(pair, sentences):
    import torch

    tokenizer, model = pair
    sentences = [normalize(s) for s in sentences]
    vectors = []
    with torch.inference_mode():
        for offset in range(0, len(sentences), 32):
            batch = tokenizer(sentences[offset:offset+32], padding=True, truncation=True,
                              max_length=128, return_tensors="pt")
            mask = batch["attention_mask"].unsqueeze(-1)
            tokens = model(**batch).last_hidden_state
            pooled = (tokens * mask).sum(1) / mask.sum(1).clamp(min=1)
            vectors.append(torch.nn.functional.normalize(pooled).numpy())
    return np.vstack(vectors)


def precompute():
    from scripts.joint_data import OUT, load_split

    frame, _ = load_split()
    train = frame[frame.fold != 0]
    vectors = encode(encoder(), train.text)
    save_cache(OUT / "normalized-encoder.npz", train, vectors)
    print(vectors.shape)


if __name__ == "__main__":
    precompute()
