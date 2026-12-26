"""Frozen MiniLM. The app restores all weights and tokenizer offline."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from joint_features import normalize

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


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
    from joint_data import OUT, load_split, digest_ids

    frame, _ = load_split()
    train = frame[frame.fold != 0]
    vectors = encode(encoder(), train.text)
    np.savez(OUT / "normalized-encoder.npz", ids=digest_ids(train), revision=REVISION, x=vectors)
    print(vectors.shape)


if __name__ == "__main__":
    precompute()
