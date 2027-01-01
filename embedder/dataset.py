"""Which cows are used for what, and the images as one array.

python embedder/dataset.py     prints the split

The split is by COW, never by image:
  train  94 cows   the network learns from them; validate.py cuts them into 3 folds
  test   50 cows   the same never-trained cows as in the audit (src/protocol.py); not used for training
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
N_FOLDS = 3
CACHE = HERE / "cache"


def split_cows(meta, vendor_splits):
    """dict(train, test) of cow ids."""
    pool = P.make_pool(meta, vendor_splits)
    test = sorted(pool["animals"] + pool["test_only"])
    return dict(train=sorted(set(meta.animal_id) - set(test)), test=test)


def make_folds(cows, seed=11):
    """The training cows cut into 3 groups at random. Every cow is in exactly one group."""
    return [sorted(str(c) for c in f) for f in np.array_split(np.random.default_rng(seed).permutation(cows), N_FOLDS)]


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
        print(f"{name:6s} {len(cows):3d} cows {int(meta.animal_id.isin(cows).sum()):5d} images")
