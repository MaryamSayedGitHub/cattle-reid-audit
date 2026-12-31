"""Uses the never-trained cows that the fair protocol leaves out (too few images, or no images in one of the periods).
They are an addition: the main protocol and its threshold do not change.

python extra_cows.py -> outputs/step10_extra_cows.json, figures/left_out_cows.png

TEST 1  independent test. The left-out cows walk up as strangers, at the threshold already chosen by run_protocol.py.
        A stranger needs no registration images, and none of these cows had any part in choosing the threshold.
TEST 2  more strangers. In every split half of the left-out cows helps to choose the threshold, the other half to test it.
TEST 3  own dates. A cow that misses one of the fixed periods gets its own periods: the first days with 5 images are the
        registration, then a gap of 5 days, then its remaining days are cut into a calibration and a test part.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import protocol as P
import run_protocol as R
from load import OUT, final_tau


def left_out(meta, splits, pool):
    """Never-trained cows outside the pool, with their image counts per period and the reason they are left out."""
    d = pd.to_datetime(meta.capture_date)
    cut, p0, p1 = pd.Timestamp(P.CUTOFF), pd.Timestamp(P.CUTOFF) + pd.Timedelta(days=P.GAP_DAYS), pd.Timestamp(P.SPLIT_PROBE)
    rows = []
    for a in sorted(set(meta.animal_id) - set(splits.animal_id) - set(pool["animals"])):
        x = d[(meta.animal_id == a).to_numpy()]
        reg, cal, test = int((x <= cut).sum()), int(((x >= p0) & (x < p1)).sum()), int((x >= p1).sum())
        why = [w for w, bad in (("registration", reg < 5), ("choosing", cal < 3), ("test", test < 3)) if bad]
        rows.append(dict(cow=a, images=len(x), registration=reg, calibration=cal, test=test,
                         first=str(x.min().date()), last=str(x.max().date()), missing=why))
    return rows


def own_windows(meta, cow, min_gal=5, min_half=3):
    """(gallery, early, late) row numbers from the cow's own dates, or None when it has too few images."""
    idx = np.flatnonzero(meta.animal_id == cow)
    d = pd.to_datetime(meta.capture_date).to_numpy()[idx]
    for cut in np.unique(d):
        gal, later = idx[d <= cut], d >= cut + np.timedelta64(P.GAP_DAYS, "D")
        if len(gal) < min_gal:
            continue
        options = [(idx[later & (d < s)], idx[d >= s]) for s in np.unique(d[later])[1:]]
        options = [(e, l) for e, l in options if min(len(e), len(l)) >= min_half]
        if options:                                      # the cut that makes the two parts most equal
            e, l = min(options, key=lambda o: abs(len(o[0]) - len(o[1])))
            return gal, e, l
        return None                                      # a later cut leaves even fewer images after the gap
    return None


def with_strangers(meta, pool, cows):
    """Pool in which `cows` can only be strangers; all their images are used."""
    none = np.array([], int)
    new = {k: dict(pool[k]) for k in ("gal", "early", "late")}
    for a in cows:
        new["early"][a], new["late"][a] = np.flatnonzero(meta.animal_id == a), none
    return dict(animals=pool["animals"], extra=list(cows), **new)


def draw(rows, path):
    """One row per left-out cow: images in each period, red where there are fewer than the protocol needs."""
    cols = [("registration", "Registration\nneeds 5"), ("calibration", "Choosing\nneeds 3"), ("test", "Test\nneeds 3")]
    need = dict(registration=5, calibration=3, test=3)
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    for k, r in enumerate(rows):
        y = len(rows) - 1 - k
        ax.text(-.1, y + .5, r["cow"], ha="right", va="center", size=10)
        for j, (key, _) in enumerate(cols):
            ax.add_patch(plt.Rectangle((j + .02, y + .05), .96, .9, color="#d5ecd5" if r[key] >= need[key] else "#f6c9c9"))
            ax.text(j + .5, y + .5, r[key], ha="center", va="center", size=10, weight="bold")
        ax.text(3.15, y + .5, f"{r['first'][5:]} to {r['last'][5:]}", va="center", size=9.5, color="#52514e")
    for j, (_, name) in enumerate(cols):
        ax.text(j + .5, len(rows) + .15, name, ha="center", va="bottom", size=10)
    ax.text(3.15, len(rows) + .15, "First and last image\n(month-day)", va="bottom", size=10)
    ax.set_xlim(-.9, 4.4); ax.set_ylim(0, len(rows) + 1.3); ax.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def short(r):
    b = r["animal_bootstrap"]
    return dict(cows=r["n_pool"], herd=r["herd_size"], tau=r["tau_per_draw"],
                **{k: b[k] for k in ("silent", "review", "auto_correct", "false_accept")})


if __name__ == "__main__":
    meta, emb, splits = R.meta, R.emb, R.splits
    pool, tau = P.make_pool(meta, splits), final_tau()
    rows = left_out(meta, splits, pool)
    cows = [r["cow"] for r in rows]

    # ---- test 1: threshold fixed, cows never used before ----
    acc = {t: {r["cow"]: [] for r in rows} for t in (R.VENDOR_TAU, tau)}
    usual = {t: [] for t in acc}
    for i in range(R.N_DRAWS):
        t_ = R.one_draw(pool, i)["tst"]
        g = emb[t_["gal_idx"]]
        for t in acc:
            usual[t].append((t_["best"][~t_["known"]] >= t).mean())
        for c in acc[tau]:
            best = (emb[np.flatnonzero(meta.animal_id == c)] @ g.T).max(1)
            for t in acc:
                acc[t][c].append((best >= t).mean())
    per = {t: {c: float(np.mean(v)) for c, v in acc[t].items()} for t in acc}
    n = {r["cow"]: r["images"] for r in rows}
    for r in rows:
        r["accepted_as_stranger"] = round(per[tau][r["cow"]], 4)
        w = own_windows(meta, r["cow"])
        r["own_dates_possible"] = w is not None
    rng = np.random.default_rng(6)
    boot = [np.mean([per[tau][c] for c in rng.choice(cows, len(cows))]) for _ in range(2000)]
    test1 = {f"{t:.2f}": dict(mean_over_cows=round(float(np.mean([per[t][c] for c in cows])), 4),
                              by_image=round(sum(per[t][c] * n[c] for c in cows) / sum(n[c] for c in cows), 4),
                              usual_test_strangers=round(float(np.mean(usual[t])), 4)) for t in acc}
    test1[f"{tau:.2f}"]["ci"] = [round(float(np.percentile(boot, q)), 4) for q in (2.5, 97.5)]

    # ---- test 2: more strangers for choosing and testing ----
    more = R.run(pool=with_strangers(meta, pool, cows))

    # ---- test 3: own dates; the herd stays at 21 so the threshold is comparable, the new cows add strangers ----
    own = {c: own_windows(meta, c) for c in cows}
    own = {c: w for c, w in own.items() if w is not None}
    big = {k: {**pool[k], **{c: w[j] for c, w in own.items()}} for j, k in enumerate(("gal", "early", "late"))}
    big["animals"] = sorted(pool["animals"] + list(own))
    extra = len(big["animals"]) - len(pool["animals"])
    dates = R.run(pool=big, n_c=R.N_CAL_STRANGERS + extra // 2, n_t=R.N_TEST_STRANGERS + extra - extra // 2)

    main = json.loads((OUT / "step3_protocol.json").read_text())["main"]
    res = dict(tau=tau, left_out=rows, n_strangers=len(cows), test1_independent=test1, main=short(main),
               test2_more_strangers=dict(short(more), cal_strangers=R.N_CAL_STRANGERS + len(cows) // 2,
                                         test_strangers=R.N_TEST_STRANGERS + len(cows) - len(cows) // 2),
               test3_own_dates=dict(short(dates), added=sorted(own), cal_strangers=R.N_CAL_STRANGERS + extra // 2,
                                    test_strangers=R.N_TEST_STRANGERS + extra - extra // 2))
    (OUT / "step10_extra_cows.json").write_text(json.dumps(res, indent=2))
    draw(rows, OUT / "figures" / "left_out_cows.png")
    print(json.dumps(res, indent=1))
