"""Step 7: image-level label scan. For every image: similarity to the OTHER images of its own label
(leave-one-out centroid) vs the best other animal's centroid.  Strong candidates = own label fits badly
AND another animal fits very well.  (Known duplicate-id pairs are reported separately.)"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from load import KIT, OUT, load

meta, emb, splits, _ = load(merge=False)   # before merging: this step shows the evidence
m = meta.reset_index(drop=True)
A = m.animal_id.to_numpy(dtype=str)
ids = sorted(set(A)); pos = {a: k for k, a in enumerate(ids)}
C = np.stack([emb[A == a].sum(0) for a in ids]); n = np.array([(A == a).sum() for a in ids])
rows = []
for i in range(len(m)):
    k = pos[A[i]]
    if n[k] < 2:
        continue
    own = C[k] - emb[i]
    s_own = float(emb[i] @ (own / np.linalg.norm(own)))
    cen = C / np.linalg.norm(C, axis=1, keepdims=True)
    o = emb[i] @ cen.T; o[k] = -1
    j = int(o.argmax())
    rows.append((m.image_id[i], A[i], m.video_id[i], m.capture_date[i], round(s_own, 3), ids[j], round(float(o[j]), 3)))
r = pd.DataFrame(rows, columns=["image_id", "label", "video_id", "date", "sim_own", "best_other", "sim_other"])
PAIRS = {frozenset(p) for p in [("cow_068", "cow_115"), ("cow_081", "cow_136")]}   # already reported as duplicate ids
r["known_pair"] = [frozenset((a, b)) in PAIRS for a, b in zip(r.label, r.best_other)]
weak = r[(r.sim_other > r.sim_own) & (r.sim_other > 0.6)]
strong = r[(r.sim_own < 0.5) & (r.sim_other > 0.8) & ~r.known_pair].sort_values("sim_other", ascending=False)
strong.to_csv(OUT / "mislabel_candidates.csv", index=False)
res = dict(images_scanned=len(r), weak_flags=len(weak), weak_flags_in_known_duplicate_pairs=int(weak.known_pair.sum()),
           strong_candidates=len(strong), strong_ids=strong.image_id.tolist())
(OUT / "step7_mislabels.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))
print(strong.to_string(index=False))

if len(strong):                       # image evidence for the strongest candidate
    s = strong.iloc[0]
    fig, ax = plt.subplots(2, 4, figsize=(9, 3.6))
    groups = [("suspect image", [s.image_id], s.label), (f"other {s.label} images", None, s.label),
              (f"{s.best_other} images", None, s.best_other)]
    pics = [[s.image_id]] + [list(m.image_id[(A == s.label) & (m.image_id != s.image_id).to_numpy()][:3])] \
        + [list(m.image_id[A == s.best_other][:3])]
    cells = [(s.image_id, f"SUSPECT label={s.label}")] + [(i, s.label) for i in pics[1][:3]] + \
            [(i, s.best_other) for i in pics[2][:3]]
    for a in ax.ravel(): a.axis("off")
    for c, (iid, t) in enumerate(cells):
        a = ax.ravel()[c if c < 4 else c + 0]
        a.imshow(Image.open(KIT / "data" / "images" / f"{iid}.jpg")); a.set_title(t, fontsize=8)
    fig.suptitle(f"{s.image_id}: sim to own label {s.sim_own}, to {s.best_other} {s.sim_other}", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "figures" / f"mislabel_{s.image_id}.png", dpi=110)
