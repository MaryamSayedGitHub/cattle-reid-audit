"""Step 1b: preview of the open-set picture (NOT the final protocol: no CI, no time split yet)."""
import json
import numpy as np
from load import OUT, load

meta, emb, splits, _ = load(fix=False)   # ids as delivered: this step describes the vendor kit
row = {i: k for k, i in enumerate(meta.image_id)}
gal = splits[splits.split == "train"]
test = splits[splits.split == "test"]
g = emb[[row[i] for i in gal.image_id]]
t = emb[[row[i] for i in test.image_id]]
trained = set(splits.animal_id)
um = meta[~meta.animal_id.isin(trained)]
u = emb[um.index.to_numpy()]
ga = gal.animal_id.to_numpy(dtype=str)
A = sorted(set(ga))
q = [0, 5, 25, 50, 75, 95, 100]
out = {
    "known_max_sim_pct": dict(zip(q, np.round(np.percentile((t @ g.T).max(1), q), 3).tolist())),
    "unknown_max_sim_pct": dict(zip(q, np.round(np.percentile((u @ g.T).max(1), q), 3).tolist())),
    "n_known_probes": len(t), "n_unknown_probes": len(u),
    "n_unknown_animals": int(um.animal_id.nunique()),
}
rng = np.random.default_rng(0)
tab = {}
for thr in [0.28, 0.6, 0.8]:
    tab[str(thr)] = {}
    for K in [5, 10, 20, 50, 94]:
        fa = []
        for _ in range(30):
            m = np.isin(ga, rng.choice(A, K, replace=False))
            fa.append(((u @ g[m].T).max(1) > thr).mean())
        tab[str(thr)][K] = round(float(np.mean(fa)), 3)
out["unknown_accept_rate_by_gallery_size"] = tab
best = u @ g.T
mx, j = best.max(1), best.argmax(1)
hi = um.assign(best=mx, match=ga[j])[mx > 0.85]
out["unknown_probes_sim_gt_0.85"] = hi.groupby(["animal_id", "match"]).size().rename("n").reset_index().to_dict("records")
(OUT / "step1b_open_set_preview.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
