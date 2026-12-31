"""Step 1: reproduce the vendor's numbers, then test the claims against the data."""
import json

import numpy as np
from sklearn.metrics import roc_curve

from load import KIT, OUT, load

meta, emb, splits, train_animals = load(fix=False)   # the kit exactly as delivered
row = {i: k for k, i in enumerate(meta.image_id)}
res = {}

# ---- 1. Re-run the vendor's evaluation exactly as evaluate.py does ----
gal = splits[splits.split == "train"]
test = splits[splits.split == "test"]
g = emb[[row[i] for i in gal.image_id]]
t = emb[[row[i] for i in test.image_id]]
nearest = (t @ g.T).argmax(1)
rank1 = float((gal.animal_id.values[nearest] == test.animal_id.values).mean())

sims = t @ t.T
iu = np.triu_indices(len(test), k=1)
lab = test.animal_id.to_numpy(dtype=str)
same = (lab[:, None] == lab[None, :])[iu]
fpr, tpr, thr = roc_curve(same, sims[iu])
i = np.nanargmin(np.abs(fpr - (1 - tpr)))
res["reproduced"] = dict(
    test_images=len(test), test_animals=int(test.animal_id.nunique()),
    rank1=round(rank1, 4), eer=round(float((fpr[i] + 1 - tpr[i]) / 2), 4),
    eer_threshold=round(float(thr[i]), 4),
    genuine=int(same.sum()), impostor=int((~same).sum()))
res["reproduced"]["pair_fpr_at_0_28"] = round(float((sims[iu][~same] >= 0.28).mean()), 5)   # vendor "false matches" at its 0.28, pair level
res["vendor_reported"] = json.load(open(KIT / "vendor" / "eval_output.json"))

# ---- 2. Overlap of animals / videos / dates between train and test ----
mm = splits.merge(meta, on=["image_id", "animal_id"])
tr, te = mm[mm.split == "train"], mm[mm.split == "test"]
res["leakage"] = dict(
    test_animals_also_in_train=f"{len(set(te.animal_id) & set(tr.animal_id))}/{te.animal_id.nunique()}",
    test_images_with_video_in_train=round(float(te.video_id.isin(set(tr.video_id)).mean()), 4),
    n_test_videos=int(te.video_id.nunique()),
    test_videos_also_in_train=len(set(te.video_id) & set(tr.video_id)),
    test_dates=int(te.capture_date.nunique()), train_dates=int(tr.capture_date.nunique()),
)

# same COW in the same video on both sides (the leakage that really matters; videos can hold several cows)
_trp = set(zip(tr.animal_id.astype(str), tr.video_id.astype(str)))
res["leakage"]["test_images_same_cow_same_video_in_train"] = round(float(np.mean(
    [(a, v) in _trp for a, v in zip(te.animal_id.astype(str), te.video_id.astype(str))])), 4)

# ---- 3. Same-video pairs inside the vendor's genuine pairs ----
vid = te.set_index("image_id").loc[test.image_id, "video_id"].to_numpy()
same_vid = (vid[:, None] == vid[None, :])[iu]
res["genuine_pairs_from_same_video"] = round(float(same_vid[same].mean()), 4)

# ---- 4. Which animals were never seen by the model? ----
ta = set(train_animals)
trained = set(splits.animal_id)           # animals that actually entered training
all_animals = set(meta.animal_id)
res["unseen"] = dict(
    in_train_animals_txt=len(ta), actually_trained=len(trained),
    never_in_train_animals=len(all_animals - ta),
    dropped_by_min_images=len(ta - trained),
    truly_unseen=len(all_animals - trained))

# ---- 5. Vendor's "<2% false matches" claim: system-level, open-set ----
# For each probe of an animal NOT in the gallery, how often does max-sim exceed 0.28?
unseen = sorted(all_animals - trained)
um = meta[meta.animal_id.isin(unseen)]
u = emb[um.index.to_numpy()]
best = (u @ g.T).max(1)
res["false_accept_unknown_at_0.28"] = dict(
    n_unknown_probes=len(um), n_unknown_animals=len(unseen),
    rate=round(float((best > 0.28).mean()), 4))
# and the vendor's own 'known' closed-set rejection rate at 0.28
res["known_probes_rejected_at_0.28"] = round(float(((t @ g.T).max(1) <= 0.28).mean()), 4)

(OUT / "step1_vendor_audit.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
