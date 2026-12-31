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


# cow_083 holds two different cows (data_issues.csv): two coat patterns, 51 and 56 images, both present on the same dates.
# One group keeps the id, the other gets a new one. The kit files are never changed, only the table in memory.
SPLIT_ID, NEW_ID = "cow_083", "cow_083b"


def two_groups(x):
    """0/1 group of every row of x (unit vectors): start from the first image and the image least like it,
    then repeat: every image joins the closer group average, and the averages are recomputed."""
    centre = np.stack([x[0], x[(x @ x[0]).argmin()]])
    group = None
    for _ in range(50):
        new = (x @ centre.T).argmax(1)
        if group is not None and (new == group).all():
            break
        group = new
        centre = np.stack([x[group == g].mean(0) for g in (0, 1)])
        centre /= np.linalg.norm(centre, axis=1, keepdims=True)
    return group


def fix_labels(meta, emb):
    """Copy of meta in which the second cow inside SPLIT_ID has its own id (NEW_ID)."""
    rows = np.flatnonzero(meta.animal_id == SPLIT_ID)
    if len(rows) == 0:
        return meta
    meta = meta.copy()
    meta.loc[meta.index[rows[two_groups(emb[rows]) == 1]], "animal_id"] = NEW_ID
    return meta


def load(fix=True):
    """Return (meta, emb, splits, train_animals); meta rows align with emb rows.
    fix=True: ids corrected by fix_labels. fix=False: ids exactly as delivered (used to audit the vendor's own numbers)."""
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
    if fix:
        meta = fix_labels(meta, emb)
    return meta, emb, splits, train_animals


def load_embeddings(kit=None):
    """(meta, emb) for any kit: needs only data/metadata.csv and embeddings/ (no vendor files, no images)."""
    kit = pathlib.Path(kit) if kit else KIT
    for f in ("data/metadata.csv", "embeddings/index.csv", "embeddings/embeddings.npy"):
        if not (kit / f).is_file():
            raise SystemExit(f"{kit / f} not found")
    meta = pd.read_csv(kit / "data" / "metadata.csv")
    index = pd.read_csv(kit / "embeddings" / "index.csv")
    emb = np.load(kit / "embeddings" / "embeddings.npy")
    if len(index) != len(emb):
        raise ValueError(f"{len(emb)} embeddings but {len(index)} rows in index.csv")
    # align metadata to the embedding order by image_id (a new kit may list them differently)
    meta = meta.set_index("image_id").loc[index.image_id].reset_index()
    return meta, emb


def final_tau():
    """The final threshold chosen by run_protocol.py (read from its output, never retyped)."""
    f = OUT / "step3_protocol.json"
    if not f.is_file():
        raise SystemExit(f"{f} not found: run src/run_protocol.py first (it chooses the final threshold).")
    return float(json.loads(f.read_text())["final_tau"]["median_of_draws"])
