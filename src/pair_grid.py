"""Step 2: image evidence. Usage: python pair_grid.py cow_068 cow_115 [n_per_animal]
Saves outputs/figures/pair_<a>_<b>.png : one row per animal, random frames, sorted by date."""
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from load import KIT, OUT, load

a, b = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 6
meta, emb, _, _ = load(merge=False)   # before merging: this step shows the evidence
(OUT / "figures").mkdir(exist_ok=True)
rng = np.random.default_rng(0)
fig, axes = plt.subplots(2, n, figsize=(2.4 * n, 5.6))
for r, aid in enumerate([a, b]):
    sub = meta[meta.animal_id == aid].sort_values(["capture_date", "capture_time"])
    pick = sub.iloc[np.linspace(0, len(sub) - 1, n).astype(int)] if len(sub) >= n else sub
    for c in range(n):
        ax = axes[r, c]; ax.axis("off")
        if c < len(pick):
            row = pick.iloc[c]
            ax.imshow(Image.open(KIT / "data" / "images" / f"{row.image_id}.jpg"))
            ax.set_title(f"{aid}\n{row.capture_date}", fontsize=8)
fig.suptitle(f"{a} (top) vs {b} (bottom)")
plt.tight_layout()
p = OUT / "figures" / f"pair_{a}_{b}.png"
fig.savefig(p, dpi=110)
print("saved", p)
