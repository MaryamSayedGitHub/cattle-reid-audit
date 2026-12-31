"""ROC curve of the known / unknown decision, one panel for each of four example thresholds.

python roc_curve.py -> outputs/roc_curve.json, figures/roc_four_thresholds.png

One threshold is one point on the curve:
  x = share of stranger images accepted as a known cow (false positive, should be low)
  y = share of known-cow images accepted                (true positive, should be high)
The curve comes from the part of each split where the threshold is CHOSEN, pooled over all splits, like the four confusion
matrices in evaluation_pipeline.py. The test part is only used for the second AUC, to check that the curve holds there.
"Accepted" does not mean "right name": wrong names are in the silent error, and that is what the threshold is chosen on.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

import protocol as P
import run_protocol as R
from evaluation_pipeline import VENDOR_TAU, confusion, pct, silent_and_review
from load import OUT, final_tau

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"


def point(best, known, correct, tau):
    c = confusion(best, known, correct, tau)
    return dict(known_accepted=round(c["TP"] / (c["TP"] + c["FN"]), 6), strangers_accepted=round(c["FP"] / (c["FP"] + c["TN"]), 6),
                **silent_and_review(c))


def panel(ax, x, y, tau, p, note):
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
    ax.plot(x, y, color=BLUE, lw=2)
    px, py = p["strangers_accepted"], p["known_accepted"]
    ax.plot([px, px, 0], [0, py, py], color=ORANGE, lw=1, ls="--")
    ax.plot(px, py, "o", ms=11, color=ORANGE, mec="white", mew=2, zorder=5, clip_on=False)
    ax.text(.97, .06, f"Known accepted: {pct(py)}\nStrangers accepted: {pct(px)}\nSilent error: {pct(p['silent'])}\nSent to a person: {pct(p['review'])}",
            ha="right", va="bottom", size=11, color=INK, linespacing=1.5, bbox=dict(fc="white", ec="none", alpha=.85))
    ax.set_title(f"Threshold {tau:.2f}: {note}", size=12, weight="bold", loc="left", color=INK)
    ticks = np.linspace(0, 1, 6)
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xticks=ticks, yticks=ticks)
    ax.set_xticklabels([f"{100 * t:.0f}%" for t in ticks]); ax.set_yticklabels([f"{100 * t:.0f}%" for t in ticks])
    ax.set_xlabel("Strangers accepted (lower is better)", color=MUTED); ax.set_ylabel("Known cows accepted (higher is better)", color=MUTED)
    ax.grid(color="#e8e8e8", lw=.8); ax.set_axisbelow(True); ax.tick_params(colors=MUTED, length=0, pad=6)
    for s in ax.spines.values():
        s.set_visible(False)


if __name__ == "__main__":
    pool, chosen = P.make_pool(R.meta, R.splits), final_tau()
    parts = {"cal": [], "tst": []}
    for i in range(R.N_DRAWS):
        d = R.one_draw(pool, i)
        for k in parts:
            parts[k].append([d[k][c] for c in ("best", "known", "correct")])
    cal, tst = ([np.concatenate(c) for c in zip(*parts[k])] for k in ("cal", "tst"))

    notes = {VENDOR_TAU: "vendor", 0.40: "still too loose", chosen: "ours", 0.70: "too strict"}
    points = {tau: point(*cal, tau) for tau in notes}
    fpr, tpr, thr = roc_curve(cal[1], cal[0])
    e = int(np.argmin(np.abs(fpr - (1 - tpr))))          # equal error rate: the vendor's way to pick a threshold
    res = dict(points={f"{t:.2f}": p for t, p in points.items()}, auc_choosing=round(float(roc_auc_score(cal[1], cal[0])), 4),
               auc_test=round(float(roc_auc_score(tst[1], tst[0])), 4),
               eer=dict(threshold=round(float(thr[e]), 3), rate=round(float(fpr[e]), 4), **{k: v for k, v in point(*cal, thr[e]).items() if k in ("silent", "review")}))
    (OUT / "roc_curve.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=1))

    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    for ax, (tau, p) in zip(axes.flat, points.items()):
        panel(ax, fpr, tpr, tau, p, notes[tau])
    fig.text(.5, .012, f"Same curve in all four panels (AUC {res['auc_choosing']:.3f}). The orange point moves with the threshold. Dotted line: guessing.",
             ha="center", size=10.5, color=MUTED)
    fig.tight_layout(rect=(0, .035, 1, 1), h_pad=2.5, w_pad=2.5)
    fig.savefig(OUT / "figures" / "roc_four_thresholds.png", dpi=130)
