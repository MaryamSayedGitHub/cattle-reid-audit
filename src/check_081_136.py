"""Evidence for the suspected id switch cow_136 -> cow_081 (reproducible version of the manual check)."""
import json
import numpy as np
import pandas as pd
import protocol as P
from load import OUT, load

meta, emb, splits, _ = load(merge=False)   # before merging: this step shows the evidence
pool = P.make_pool(meta, splits, exclude=("cow_081", "cow_136"), test_only=False)
A = pool["animals"]
gi, gl = [], []
for a in A:
    gi.append(pool["gal"][a][:10]); gl += [a] * len(gi[-1])
g136 = meta.index[meta.animal_id == "cow_136"].to_numpy()[:10]
gi.append(g136); gl += ["cow_136"] * len(g136)
gi, gl = np.concatenate(gi), np.array(gl)
p081 = meta.index[meta.animal_id == "cow_081"].to_numpy()
S = emb[p081] @ emb[gi].T
top = pd.Series(gl[S.argmax(1)]).value_counts()
res = dict(n_probes_081=len(p081), n_candidate_galleries=len(set(gl)),
           top1_counts=top.head(4).to_dict(),
           mean_sim_081_to_136=round(float((emb[p081] @ emb[g136].T).mean()), 3),
           mean_sim_081_to_other_animals=round(float(np.mean([(emb[p081] @ emb[pool["gal"][a][:10]].T).mean() for a in A])), 3),
           date_range_136=[meta[meta.animal_id == "cow_136"].capture_date.min(), meta[meta.animal_id == "cow_136"].capture_date.max()],
           date_range_081=[meta[meta.animal_id == "cow_081"].capture_date.min(), meta[meta.animal_id == "cow_081"].capture_date.max()])
(OUT / "step3b_081_136_check.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))
