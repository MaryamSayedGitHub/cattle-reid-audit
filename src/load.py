"""Shared loading helpers. KIT can be overridden with the KIT env var."""
import os
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
KIT = pathlib.Path(os.environ.get("KIT", ROOT / "kit"))
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def load():
    """Return (meta, emb, splits, train_animals); meta rows align with emb rows."""
    meta = pd.read_csv(KIT / "data" / "metadata.csv")
    index = pd.read_csv(KIT / "embeddings" / "index.csv")
    emb = np.load(KIT / "embeddings" / "embeddings.npy")
    assert (index.image_id.values == meta.image_id.values).all(), "index/metadata order mismatch"
    assert emb.shape[0] == len(meta)
    splits = pd.read_csv(KIT / "vendor" / "splits.csv")
    train_animals = (KIT / "vendor" / "train_animals.txt").read_text().split()
    return meta, emb, splits, train_animals
