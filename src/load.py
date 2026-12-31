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


# Label fixes (evidence in data_issues.csv). The kit files are never changed, only the table in memory.
# 1. cow_083 holds two different cows (data_issues.csv): two coat patterns, 51 and 56 images, both present on the same dates.
# One group keeps the id, the other gets a new one.
SPLIT_ID, NEW_ID = "cow_083", "cow_083b"
# 2. One cow under two ids. cow_068 was used in training, so cow_115 is a trained cow too and leaves the fair protocol.
SAME_COW = {"cow_081": "cow_136", "cow_115": "cow_068"}
# 3. A single image stored under the wrong cow.
WRONG_IMAGE = {"img_01714": ("cow_095", "cow_001")}      # image: (id as delivered, corrected id)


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


def fix_labels(meta, emb, merge=True):
    """Copy of meta with corrected ids. merge=False applies fix 1 only: the checks that show the evidence for
    fixes 2 and 3 need to see the two ids and the wrong image as they were delivered."""
    meta = meta.copy()
    rows = np.flatnonzero(meta.animal_id == SPLIT_ID)
    if len(rows):
        meta.loc[meta.index[rows[two_groups(emb[rows]) == 1]], "animal_id"] = NEW_ID
    if merge:
        for image, (old, new) in WRONG_IMAGE.items():
            meta.loc[(meta.image_id == image) & (meta.animal_id == old), "animal_id"] = new
        meta["animal_id"] = meta.animal_id.replace(SAME_COW)
    return meta


def load(fix=True, merge=True):
    """Return (meta, emb, splits, train_animals); meta rows align with emb rows.
    fix=True: ids corrected by fix_labels (merge: see there). fix=False: ids exactly as delivered (used to audit the vendor's own numbers)."""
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
        meta = fix_labels(meta, emb, merge)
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
