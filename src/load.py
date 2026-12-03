"""Shared loading helpers. KIT can be overridden with the KIT env var."""
import json
import os
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
KIT = pathlib.Path(os.environ.get("KIT", ROOT / "kit"))
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


REQUIRED = ["data/metadata.csv", "embeddings/index.csv", "embeddings/embeddings.npy",
            "vendor/splits.csv", "vendor/train_animals.txt"]


def check_inputs():
    """Fail early with an actionable message instead of a raw FileNotFoundError."""
    if not KIT.is_dir():
        raise SystemExit(f"KIT folder not found: {KIT}\nSet it to the folder that contains data/, embeddings/ and vendor/ "
                         "(PowerShell: $env:KIT='D:\\path\\CVCY-DBG2'; bash: export KIT=/path/CVCY-DBG2).")
    missing = [f for f in REQUIRED if not (KIT / f).is_file()]
    if missing:
        raise SystemExit(f"KIT={KIT} is missing: {', '.join(missing)}. Is KIT the inner folder that holds data/, embeddings/, vendor/?")


def load():
    """Return (meta, emb, splits, train_animals); meta rows align with emb rows."""
    check_inputs()
    meta = pd.read_csv(KIT / "data" / "metadata.csv")
    index = pd.read_csv(KIT / "embeddings" / "index.csv")
    emb = np.load(KIT / "embeddings" / "embeddings.npy")
    if not (index.image_id.values == meta.image_id.values).all():
        raise ValueError("embeddings/index.csv and data/metadata.csv list the images in a different order")
    if emb.shape[0] != len(meta):
        raise ValueError(f"{emb.shape[0]} embeddings but {len(meta)} metadata rows")
    splits = pd.read_csv(KIT / "vendor" / "splits.csv")
    train_animals = (KIT / "vendor" / "train_animals.txt").read_text().split()
    return meta, emb, splits, train_animals


def final_tau():
    """The final threshold chosen by run_protocol.py (read from its output, never retyped)."""
    f = OUT / "step3_protocol.json"
    if not f.is_file():
        raise SystemExit(f"{f} not found: run src/run_protocol.py first (it chooses the final threshold).")
    return float(json.loads(f.read_text())["final_tau"]["median_of_draws"])
