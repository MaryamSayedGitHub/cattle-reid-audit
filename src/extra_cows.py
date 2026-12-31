"""The 13 never-trained cows with too few images in some period: what each one is used for, and what they change.

python extra_cows.py -> outputs/step10_extra_cows.json, figures/few_image_cows.png

First version of the protocol: a cow needed images in all three periods, so these 13 were left out (37 cows used).
Now (protocol.make_pool): a cow with enough images to be registered and to choose the threshold is used like any other,
the rest are strangers in the test part. All 50 never-trained cows are used. This script reports both results side by side.
"""
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import protocol as P
import run_protocol as R
from load import OUT


def few_images(meta, pool, strict):
    """Cows the first version left out, with their image counts per period and their role now."""
    d = pd.to_datetime(meta.capture_date)
    cut, p0, p1 = pd.Timestamp(P.CUTOFF), pd.Timestamp(P.CUTOFF) + pd.Timedelta(days=P.GAP_DAYS), pd.Timestamp(P.SPLIT_PROBE)
    rows = []
    for a in sorted(set(pool["animals"] + pool["test_only"]) - set(strict["animals"])):
        x = d[(meta.animal_id == a).to_numpy()]
        rows.append(dict(cow=a, images=len(x), registration=int((x <= cut).sum()), calibration=int(((x >= p0) & (x < p1)).sum()),
                         test=int((x >= p1).sum()), role="like any other cow" if a in pool["animals"] else "test stranger"))
    return sorted(rows, key=lambda r: (r["role"], r["cow"]))


def confusions(pool):
    """Over all splits: which registered cow is logged as which other cow, and how often each test_only cow is accepted."""
    wrong, seen, accepted = Counter(), Counter(), Counter()
    for i in range(R.N_DRAWS):
        d = R.one_draw(pool, i)
        t = d["tst"]
        top = t["gal_lab"][(R.emb[t["idx"]] @ R.emb[t["gal_idx"]].T).argmax(1)]
        acc = t["best"] >= d["tau"]
        bad = acc & t["known"] & ~t["correct"]
        wrong.update(zip(t["animal"][bad].tolist(), top[bad].tolist()))
        for a in pool["test_only"]:
            mine = t["animal"] == a
            seen[a] += int(mine.sum()); accepted[a] += int(acc[mine].sum())
    total = sum(wrong.values())
    return ([dict(cow=a, logged_as=b, share_of_wrong_names=round(n / total, 4)) for (a, b), n in wrong.most_common(3)],
            {a: round(accepted[a] / seen[a], 4) for a in pool["test_only"]})


def draw(rows, path):
    """One row per cow: images in each period, red where there are fewer than needed, and what the cow is used for."""
    cols = [("registration", "Registration\nneeds 5", 5), ("calibration", "Choosing\nneeds 3", 3), ("test", "Test\n0 is allowed", 0)]
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    for k, r in enumerate(rows):
        y = len(rows) - 1 - k
        ax.text(-.1, y + .5, r["cow"], ha="right", va="center", size=10)
        for j, (key, _, need) in enumerate(cols):
            ax.add_patch(plt.Rectangle((j + .02, y + .05), .96, .9, color="#d5ecd5" if r[key] >= need else "#f6c9c9"))
            ax.text(j + .5, y + .5, r[key], ha="center", va="center", size=10, weight="bold")
        ax.text(3.15, y + .5, r["role"], va="center", size=10)
    for j, (_, name, _) in enumerate(cols):
        ax.text(j + .5, len(rows) + .15, name, ha="center", va="bottom", size=10)
    ax.text(3.15, len(rows) + .15, "Used as", va="bottom", size=10)
    ax.set_xlim(-.9, 4.6); ax.set_ylim(0, len(rows) + 1.3); ax.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def short(r):
    b = r["animal_bootstrap"]
    return dict(cows=r["n_pool"] + r["n_test_only"], herd=r["herd_size"], cal_strangers=R.N_CAL_STRANGERS,
                test_strangers=R.N_TEST_STRANGERS + r["n_test_only"], tau=r["tau_per_draw"],
                **{k: b[k] for k in ("silent", "review", "auto_correct", "false_accept")})


if __name__ == "__main__":
    pool = P.make_pool(R.meta, R.splits)
    strict = P.make_pool(R.meta, R.splits, min_late=3, test_only=False)
    rows = few_images(R.meta, pool, strict)
    wrong, accepted = confusions(pool)
    for r in rows:
        r["accepted_as_stranger"] = accepted.get(r["cow"])
    res = dict(cows=rows, most_common_wrong_names=wrong,
               main=short(json.loads((OUT / "step3_protocol.json").read_text())["main"]), without_the_13=short(R.run(pool=strict)))
    (OUT / "step10_extra_cows.json").write_text(json.dumps(res, indent=2))
    draw(rows, OUT / "figures" / "few_image_cows.png")
    print(json.dumps(res, indent=1))
