"""Step 5: are the 839 'multi-animal' videos a labelling problem? (answer: no - they are multi-cow clips)
Also refines the vendor leakage number: same COW in the same video, train vs test."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from load import KIT, OUT, load

meta, emb, splits, _ = load(fix=False)   # ids as delivered: this step describes the vendor kit
m = meta.reset_index(drop=True)
A = m.animal_id.to_numpy(dtype=str)
byvid = m.groupby("video_id").indices
n_an = m.groupby("video_id").animal_id.nunique()
multi = list(n_an[n_an > 1].index)

diff, same = [], []
for vid in multi:
    idx = byvid[vid]; a = A[idx]
    S = emb[idx] @ emb[idx].T
    iu = np.triu_indices(len(idx), 1)
    d = (a[:, None] != a[None, :])[iu]
    diff += list(S[iu][d]); same += list(S[iu][~d])
diff, same = np.array(diff), np.array(same)
rng = np.random.default_rng(0)
i, j = rng.integers(0, len(m), 200000), rng.integers(0, len(m), 200000)
base = (emb[i] * emb[j]).sum(1)[A[i] != A[j]]

# vendor split: same cow in same video on both sides of the split
sp = splits.merge(meta, on=["image_id", "animal_id"])
tr, te = sp[sp.split == "train"], sp[sp.split == "test"]
trp = set(zip(tr.animal_id.astype(str), tr.video_id.astype(str)))
same_cow_same_video = float(np.mean([(a, v) in trp for a, v in zip(te.animal_id.astype(str), te.video_id.astype(str))]))

t = m.assign(t=m.capture_date + " " + m.capture_time).groupby("video_id").t.nunique()
res = dict(videos=len(n_an), multi_animal_videos=len(multi),
           animals_per_video=n_an.value_counts().sort_index().to_dict(),
           videos_with_several_timestamps=int((t > 1).sum()),
           videos_spanning_two_dates=int((m.groupby("video_id").capture_date.nunique() > 1).sum()),
           diff_animal_pairs_in_same_video=dict(n=len(diff), median=round(float(np.median(diff)), 3),
                                                max=round(float(diff.max()), 3), share_above_0_8=float((diff > .8).mean())),
           same_animal_pairs_in_same_video=dict(n=len(same), median=round(float(np.median(same)), 3)),
           random_diff_animal_pairs_median=round(float(np.median(base)), 3),
           vendor_test_same_cow_same_video_in_train=round(same_cow_same_video, 4))
(OUT / "step5_videos.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))

# image evidence: the biggest multi-animal video, 2 frames per animal
vid = max(multi, key=lambda v: len(byvid[v]))
idx = byvid[vid]; animals = sorted(set(A[idx]))[:6]
fig, ax = plt.subplots(len(animals), 2, figsize=(5.2, 1.9 * len(animals)))
for r, a in enumerate(animals):
    pick = [k for k in idx if A[k] == a][:2]
    for c in range(2):
        ax[r, c].axis("off")
        if c < len(pick):
            ax[r, c].imshow(Image.open(KIT / "data" / "images" / f"{m.image_id[pick[c]]}.jpg"))
            ax[r, c].set_title(f"{a}", fontsize=8)
fig.suptitle(f"{vid}: {len(idx)} images, {len(set(A[idx]))} animals", fontsize=9)
fig.tight_layout(); (OUT / "figures").mkdir(exist_ok=True)
fig.savefig(OUT / "figures" / f"video_{vid}.png", dpi=110)
print("figure:", vid)
