"""Step 8: (a) per-cow accuracy (averages hide weak cows)  (b) lighting check.

python per_cow_lighting.py -> outputs/step8_per_cow_lighting.json, outputs/per_cow.csv, figures/per_cow_lighting.png

Lighting: all images were taken 12:00-15:xx (no morning/evening/night/outdoor), so time of day cannot test
the vendor's lighting claim. As a proxy we use image brightness (mean grey level), which varies 4x in the data.
Probes are binned by brightness tercile and by |probe brightness - mean brightness of that cow's enrolment images|.
Intervals: cow-level bootstrap (1000 resamples of animals).
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import protocol as P
from load import KIT, OUT, final_tau, load

TAU, N_DRAWS, N_C, N_T = final_tau(), 200, 8, 8      # TAU comes from run_protocol.py, not retyped
meta, emb, splits, _ = load()

# ---- brightness of every image (proxy for lighting) ----
bright = np.array([np.asarray(Image.open(KIT / "data" / "images" / f"{i}.jpg").convert("L").resize((64, 64))).mean()
                   for i in meta.image_id])
hours = pd.to_datetime(meta.capture_time, format="%H:%M:%S").dt.hour
q = np.quantile(bright, [1 / 3, 2 / 3])
pool = P.make_pool(meta, splits)
A = pool["animals"]
EVERY = A + pool["test_only"]          # test_only cows are strangers only
both = {a: np.concatenate([pool["early"][a], pool["late"][a]]) for a in EVERY}   # all post-gap probes

# per animal / bin counters: known -> ok, wrong, unk ; stranger -> fa, n
def cnt(): return dict(kn=0, ok=0, wrong=0, unk=0, sn=0, fa=0)
per = {a: cnt() for a in EVERY}
bins = {"bright": {}, "gap": {}}        # name -> animal -> counters
gal_b = {a: bright[pool["gal"][a]].mean() for a in A}
gap_all = np.concatenate([np.abs(bright[both[a]] - gal_b[a]) for a in A])
gq = np.quantile(gap_all, [1 / 3, 2 / 3])
names = ["low", "mid", "high"]

def add(store, key, a, known, ok, wrong, unk, fa):
    c = store.setdefault(key, {}).setdefault(a, cnt())
    if known:
        c["kn"] += 1; c["ok"] += ok; c["wrong"] += wrong; c["unk"] += unk
    else:
        c["sn"] += 1; c["fa"] += fa

for i in range(N_DRAWS):
    rng = np.random.default_rng([8, i])
    perm = list(rng.permutation(A)); Cs = perm[:N_C]; Ts = perm[N_C:N_C + N_T] + pool["test_only"]; R = perm[N_C + N_T:]
    sc = P.score(emb, pool, R, both, Ts, ["early", "late"], rng)
    acc = sc["best"] >= TAU
    for k in range(len(acc)):
        a = sc["animal"][k]; known = bool(sc["known"][k]); j = sc["idx"][k]
        ok = acc[k] and sc["correct"][k]; wrong = acc[k] and not sc["correct"][k]; unk = not acc[k]
        add({"x": per}, "x", a, known, ok, wrong, unk, acc[k])
        b = names[int(np.searchsorted(q, bright[j]))]
        add(bins["bright"], b, a, known, ok, wrong, unk, acc[k])
        g = names[int(np.searchsorted(gq, abs(bright[j] - gal_b[a])))] if a in gal_b else None
        if g:                      # a test_only cow has no enrolment images to compare with
            add(bins["gap"], g, a, known, ok, wrong, unk, acc[k])

# ---- per cow table ----
rows = []
for a in A:
    c = per[a]
    rows.append(dict(animal=a, enrol_images=len(pool["gal"][a]), probe_images=len(both[a]),
                     as_registered_auto_ok=c["ok"] / c["kn"] if c["kn"] else np.nan,
                     as_registered_wrong=c["wrong"] / c["kn"] if c["kn"] else np.nan,
                     as_registered_to_person=c["unk"] / c["kn"] if c["kn"] else np.nan,
                     as_stranger_accepted=c["fa"] / c["sn"] if c["sn"] else np.nan,
                     mean_brightness=float(bright[both[a]].mean())))
pc = pd.DataFrame(rows).sort_values("as_registered_auto_ok")
pc.round(3).to_csv(OUT / "per_cow.csv", index=False)

# ---- bootstrap over animals for the bin tables ----
rng = np.random.default_rng(5)
def boot(store):
    out = {}
    for b in names:
        d = store.get(b, {})
        arr = np.array([[d[a][k] for k in ("kn", "ok", "wrong", "unk", "sn", "fa")] if a in d else [0] * 6 for a in EVERY], float)
        def stat(M):
            kn, sn = M[:, 0].sum(), M[:, 4].sum()
            return [M[:, 1].sum() / kn, M[:, 2].sum() / kn, M[:, 3].sum() / kn, M[:, 5].sum() / sn if sn else np.nan]
        pt = stat(arr)
        bs = np.array([stat(arr[rng.integers(0, len(EVERY), len(EVERY))]) for _ in range(1000)])
        lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
        out[b] = {n: dict(point=round(float(p), 4), lo=round(float(l), 4), hi=round(float(h), 4))
                  for n, p, l, h in zip(["auto_ok", "wrong_cow", "to_person", "stranger_accepted"], pt, lo, hi)}
        out[b]["n_known_probes"] = int(arr[:, 0].sum()); out[b]["n_stranger_probes"] = int(arr[:, 4].sum())
    return out

ok_pc = pc.as_registered_auto_ok.dropna()
res = dict(
    settings=dict(tau=TAU, draws=N_DRAWS, herd_size=len(A) - N_C - N_T, pool=len(A)),
    capture_hours=hours.value_counts().sort_index().to_dict(),
    brightness_percentiles={k: round(float(v), 1) for k, v in zip(["min", "p25", "median", "p75", "max"], np.percentile(bright, [0, 25, 50, 75, 100]))},
    brightness_tercile_edges=[round(float(x), 1) for x in q],
    gap_tercile_edges=[round(float(x), 1) for x in gq],
    per_cow=dict(n_cows=int(len(ok_pc)), auto_ok_mean=round(float(ok_pc.mean()), 3), auto_ok_median=round(float(ok_pc.median()), 3),
                 auto_ok_min=round(float(ok_pc.min()), 3), share_below_50pct=round(float((ok_pc < 0.5).mean()), 3),
                 share_below_70pct=round(float((ok_pc < 0.7).mean()), 3),
                 worst5=pc.head(5)[["animal", "as_registered_auto_ok", "as_registered_wrong", "as_stranger_accepted"]].round(3).to_dict("records"),
                 highest_stranger_accept=pc.sort_values("as_stranger_accepted", ascending=False).head(5)[["animal", "as_stranger_accepted"]].round(3).to_dict("records")),
    by_brightness=boot(bins["bright"]), by_brightness_gap_to_enrolment=boot(bins["gap"]),
)
json.dump(res, open(OUT / "step8_per_cow_lighting.json", "w"), indent=1)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(ok_pc, bins=12, color="#4a7ebb"); ax[0].set_xlabel("share of a cow's passages logged correctly without help (tau " + str(TAU) + ")")
ax[0].set_ylabel("number of cows"); ax[0].set_title(f"Per-cow accuracy ({len(ok_pc)} cows)")
x = np.arange(3); w = 0.38
for off, key, lab in [(-w / 2, "by_brightness", "probe brightness"), (w / 2, "by_brightness_gap_to_enrolment", "brightness gap to enrolment")]:
    v = [res[key][b]["auto_ok"] for b in names]
    ax[1].bar(x + off, [d["point"] for d in v], w, yerr=[[d["point"] - d["lo"] for d in v], [d["hi"] - d["point"] for d in v]], label=lab, capsize=3)
ax[1].set_xticks(x); ax[1].set_xticklabels(["low tercile", "mid", "high"]); ax[1].set_ylim(0, 1)
ax[1].set_ylabel("correct automatic log (registered cows)"); ax[1].legend(fontsize=8); ax[1].set_title("Lighting proxy (95% cow-level CI)")
fig.tight_layout(); fig.savefig(OUT / "figures" / "per_cow_lighting.png", dpi=140)
print(json.dumps({k: res[k] for k in ["per_cow", "by_brightness", "by_brightness_gap_to_enrolment"]}, indent=1))
