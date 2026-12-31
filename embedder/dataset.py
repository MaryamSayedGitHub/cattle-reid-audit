"""Which cows are used for what, and the images as one array.

python embedder/dataset.py     prints the split

The split is by COW, never by image:
  train       74 cows   the network learns from them
  validation  20 cows   used to choose which epoch to keep
  test        50 cows   the same never-trained cows as in the audit (src/protocol.py); not used for training or for any choice
Labels are the corrected ones from src/load.py.
"""
import pathlib
import sys

import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import protocol as P  # noqa: E402
from load import KIT, load  # noqa: E402

HEIGHT, WIDTH = 168, 336      # the cow crops are about 2.3 times wider than high; a square would distort the coat pattern
N_VALIDATION = 20
CACHE = HERE / "cache"


def split_cows(meta, vendor_splits, seed=7):
    """dict(train, validation, test) of cow ids. Validation cows need images in both periods, like registered cows in the test."""
    pool = P.make_pool(meta, vendor_splits)
    test = sorted(pool["animals"] + pool["test_only"])
    rest = sorted(set(meta.animal_id) - set(test))
    first = meta[meta.capture_date <= P.CUTOFF].animal_id.value_counts()
    later = meta[meta.capture_date >= "2020-02-21"].animal_id.value_counts()
    usable = [c for c in rest if first.get(c, 0) >= 5 and later.get(c, 0) >= 5]
    validation = sorted(str(c) for c in np.random.default_rng(seed).choice(usable, N_VALIDATION, replace=False))
    return dict(train=[c for c in rest if c not in validation], validation=validation, test=test)


def images(meta):
    """uint8 array (image, HEIGHT, WIDTH, 3) in the order of meta. Built once, then read from embedder/cache/."""
    file = CACHE / f"images_{HEIGHT}x{WIDTH}.npy"
    if not file.exists():
        from concurrent.futures import ThreadPoolExecutor
        CACHE.mkdir(exist_ok=True)

        def read(image_id):
            return np.asarray(Image.open(KIT / "data" / "images" / f"{image_id}.jpg").convert("RGB").resize((WIDTH, HEIGHT), Image.BICUBIC))
        with ThreadPoolExecutor(8) as pool:
            np.save(file, np.stack(list(pool.map(read, meta.image_id))))
    return np.load(file)


if __name__ == "__main__":
    meta, _, vendor_splits, _ = load()
    for name, cows in split_cows(meta, vendor_splits).items():
        print(f"{name:11s} {len(cows):3d} cows {int(meta.animal_id.isin(cows).sum()):5d} images")
