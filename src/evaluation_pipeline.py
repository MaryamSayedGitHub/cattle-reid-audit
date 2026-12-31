"""Evaluation pipeline: the same known / unknown decision scored in three stages, each with a confusion matrix and accuracy.

python evaluation_pipeline.py -> outputs/evaluation_pipeline.json, figures/eval_1_vendor_test.png,
                                 figures/eval_2_unseen_cows.png, figures/eval_3a_four_thresholds.png,
                                 figures/eval_3_before_after.png, figures/eval_3_final_test.png

The vendor stages use the ids as delivered, stage 3 the corrected ids (load.py).

STAGE 1  vendor gallery + vendor test images, 0.28. The same 94 cows as in training, new images. No unknown cow is tested.
STAGE 2  vendor gallery + vendor test images + every image of the 51 ids the model never saw (all unknown), 0.28.
STAGE 3  fair protocol (run_protocol.py): 26 never-trained cows registered, 16 other cows as unknown, later dates.
         Before = vendor 0.28, after = the threshold chosen on the calibration part of each draw.
         3a shows four example thresholds on the CALIBRATION part, where the threshold is chosen. The test part is
         never used to choose, only for the final before / after.
         An image is scored in many draws, so this stage shows row percentages, not image counts.

Known = registered in the gallery (not "seen in training"). A true positive only means "accepted"; an accepted known
cow can still get another cow's id (wrong_id).

Accuracy (an answer is right when a known cow gets its own id, or an unknown cow is called unknown):
  known / unknown   right answers among the known / the unknown images
  overall           right answers among all images; depends on how many unknown images happen to be in the set
  farm mix          known and unknown accuracy weighted 95% / 5% (assumed share of strangers at the gate)
  balanced          plain mean of the known and the unknown accuracy = the "final score" written under every matrix.
                    It describes a matrix, it does not choose the threshold: the 1% limit on silent error does (run_protocol.py)
Farm mix hides stranger errors because strangers are rare: read it together with the unknown accuracy.
"""
import json
from decimal import ROUND_HALF_UP, Decimal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import protocol as P
from load import OUT, final_tau, load

VENDOR_TAU = 0.28


def confusion(best, known, correct, tau):
    """Counts at threshold tau. correct = best match has the right id (always False for unknown cows)."""
    acc, known, correct = np.asarray(best) >= tau, np.asarray(known, bool), np.asarray(correct, bool)
    return dict(TP=int((acc & known).sum()), FN=int((~acc & known).sum()),
                FP=int((acc & ~known).sum()), TN=int((~acc & ~known).sum()),
                wrong_id=int((acc & known & ~correct).sum()))


def rates(c):
    """Row shares: TP, FN and wrong_id of the known images; FP and TN of the unknown images (None if a row is empty)."""
    k, u = c["TP"] + c["FN"], c["FP"] + c["TN"]
    row = dict(TP=k, FN=k, wrong_id=k, FP=u, TN=u)
    return {n: round(c[n] / row[n], 6) if row[n] else None for n in ("TP", "FN", "FP", "TN", "wrong_id")}


def accuracy(c, share=P.STRANGER_SHARE):
    """Accuracies defined in the module docstring. None when the set holds no known or no unknown image."""
    k, u, right = c["TP"] + c["FN"], c["FP"] + c["TN"], c["TP"] - c["wrong_id"]
    known, unknown = (right / k if k else None), (c["TN"] / u if u else None)
    both = known is not None and unknown is not None
    res = dict(known=known, unknown=unknown, overall=(right + c["TN"]) / (k + u),
               farm_mix=(1 - share) * known + share * unknown if both else None,
               balanced=(known + unknown) / 2 if both else None)
    return {n: None if v is None else round(v, 6) for n, v in res.items()}


def draw(ax, c, title, counts):
    r = rates(c)
    cells = [(0, 1, "TP", "True positive", "known,\naccepted", "#d5ecd5"), (1, 1, "FN", "False negative", "known,\nsent to a person", "#f0efec"),
             (0, 0, "FP", "False positive", "unknown,\naccepted as known", "#f6c9c9"), (1, 0, "TN", "True negative", "unknown,\nsent to a person", "#f0efec")]
    for x, y, key, name, what, color in cells:
        if r[key] is None:
            color, what, share = "#ffffff", "no unknown cow\nin this test", "not tested"
        else:
            share = pct(r[key])
        if key == "TP":
            what = "known, accepted:"
        shown = f"{c[key]:,}" if counts and r[key] is not None else share
        ax.add_patch(plt.Rectangle((x + .01, y + .01), .98, .98, color=color, lw=0))
        ax.text(x + .5, y + .78, name, ha="center", va="center", size=11, weight="bold")
        ax.text(x + .5, y + .52, shown, ha="center", va="center", size=25 if r[key] is not None else 16, weight="bold")
        if key == "TP":  # accepted is not the same as right: show how many got another cow's name (a silent error)
            ax.text(x + .5, y + .30, f"{what} {share} of row" if counts else what, ha="center", va="center", size=9, color="#52514e")
            ax.text(x + .5, y + .20, f"right name {pct(r['TP'] - r['wrong_id'])}", ha="center", va="center", size=9.5, weight="bold", color="#1b6e1b")
            ax.text(x + .5, y + .10, f"WRONG name {pct(r['wrong_id'])}", ha="center", va="center", size=9.5, weight="bold", color="#b42318")
            continue
        ax.text(x + .5, y + .22, f"{what}\n{share} of row" if counts and r[key] is not None else what, ha="center", va="center", size=9, color="#52514e")
    ax.set(xlim=(0, 2), ylim=(0, 2))
    ax.set_xticks([.5, 1.5], ["System: known", "System: unknown"])
    ax.set_yticks([1.5, .5], ["Truth:\nknown", "Truth:\nunknown"])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, labelsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, size=10.5, weight="bold", pad=12)
    a = accuracy(c)
    none = a["balanced"] is None
    ax.text(1, -.09, "Final score: none" if none else f"Final score (balanced accuracy): {pct(a['balanced'])}", ha="center", va="top", size=11, weight="bold")
    ax.text(1, -.25, "no unknown cow was tested" if none else f"(known, right name {pct(a['known'])} + unknown, rejected {pct(a['unknown'])}) / 2",
            ha="center", va="top", size=9, color="#52514e")


def vendor_stages(meta, emb, splits):
    """Stage 1 and stage 2 at the vendor's threshold."""
    row = {i: k for k, i in enumerate(meta.image_id)}
    gal, test = splits[splits.split == "train"], splits[splits.split == "test"]
    unseen = meta[~meta.animal_id.isin(set(splits.animal_id))]
    g = emb[[row[i] for i in gal.image_id]]
    S = emb[[row[i] for i in test.image_id]] @ g.T
    right = gal.animal_id.to_numpy()[S.argmax(1)] == test.animal_id.to_numpy()
    stage1 = confusion(S.max(1), np.ones(len(S), bool), right, VENDOR_TAU)
    best = (emb[unseen.index.to_numpy()] @ g.T).max(1)
    new = confusion(best, np.zeros(len(best), bool), np.zeros(len(best), bool), VENDOR_TAU)
    return stage1, {k: stage1[k] + new[k] for k in stage1}


def silent_and_review(c, share=P.STRANGER_SHARE):
    """Same definitions as protocol.curves: passages logged under a wrong id, and passages sent to a person."""
    k, u = c["TP"] + c["FN"], c["FP"] + c["TN"]
    return dict(silent=round((1 - share) * c["wrong_id"] / k + share * c["FP"] / u, 6),
                review=round((1 - share) * c["FN"] / k + share * c["TN"] / u, 6))


def fair_stage(R, taus):
    """Pooled over the draws of run_protocol.py: calibration part at the example thresholds `taus`, test part before and after."""
    pool = P.make_pool(R.meta, R.splits)
    calib, before, after = {tau: {} for tau in taus}, {}, {}
    for i in range(R.N_DRAWS):
        d = R.one_draw(pool, i)
        jobs = [(calib[tau], d["cal"], tau) for tau in taus]
        jobs += [(before, d["tst"], VENDOR_TAU), (after, d["tst"], d["tau"])]
        for total, t, tau in jobs:
            for k, v in confusion(t["best"], t["known"], t["correct"], tau).items():
                total[k] = total.get(k, 0) + v
    return calib, before, after


def pct(v):
    """Share -> percent, rounded half-up like report/build_report.py, so figures and report print the same digits."""
    return "not tested" if v is None else f"{Decimal(str(round(100 * v, 6))).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}%"


if __name__ == "__main__":
    import run_protocol as R

    chosen = final_tau()
    raw, emb, splits, _ = load(fix=False)
    stage1, stage2 = vendor_stages(raw, emb, splits)
    # four examples for stage 3a; the protocol itself tries all 80 thresholds of P.GRID
    examples, grid = (VENDOR_TAU, 0.40, chosen, 0.70), [round(float(t), 2) for t in P.GRID]
    pooled, before, after = fair_stage(R, sorted({*examples, *grid}))
    calib = {tau: pooled[tau] for tau in examples}
    best = max(grid, key=lambda t: accuracy(pooled[t])["balanced"])
    stages = [("stage1_vendor_test_0.28", stage1), ("stage2_plus_51_unseen_0.28", stage2),
              ("stage3_fair_before_0.28", before), ("stage3_fair_after_chosen", after)]
    res = {n: dict(row_rates=rates(c), accuracy=accuracy(c)) for n, c in stages}
    for n, c in stages[:2]:
        res[n]["counts"] = c
    for n, c in stages[1:]:  # stage 1 has no unknown cow, so no silent error can be calculated
        res[n].update(silent_and_review(c))
    res["stage3a_calibration_examples"] = {f"{tau:.2f}": dict(row_rates=rates(c), accuracy=accuracy(c), **silent_and_review(c))
                                           for tau, c in calib.items()}
    # for the report only: which threshold the final score would pick, and what it would cost
    res["best_final_score_on_calibration"] = dict(threshold=best, balanced=accuracy(pooled[best])["balanced"], **silent_and_review(pooled[best]))
    res["settings"] = dict(vendor_tau=VENDOR_TAU, draws=R.N_DRAWS, stranger_share=P.STRANGER_SHARE)
    (OUT / "evaluation_pipeline.json").write_text(json.dumps(res, indent=2))

    cols = ["known", "unknown", "overall", "farm_mix", "balanced"]
    print("accuracy".ljust(29) + "".join(k.rjust(12) for k in cols))
    for n, c in stages:
        print(n.ljust(29) + "".join(pct(res[n]["accuracy"][k]).rjust(12) for k in cols))

    print("\nstage 3a, calibration part".ljust(30) + "".join(k.rjust(12) for k in ("TP", "FN", "FP", "TN", "silent", "review")))
    for tau, r in res["stage3a_calibration_examples"].items():
        vals = [r["row_rates"][k] for k in ("TP", "FN", "FP", "TN")] + [r["silent"], r["review"]]
        print(f"threshold {tau}".ljust(29) + "".join(pct(v).rjust(12) for v in vals))

    (OUT / "figures").mkdir(exist_ok=True)
    for c, title, name in ((stage1, "Stage 1: vendor test, 0.28 (images)", "eval_1_vendor_test.png"),
                           (stage2, "Stage 2: 51 unseen ids added, 0.28 (images)", "eval_2_unseen_cows.png")):
        fig, ax = plt.subplots(figsize=(5.6, 5.0))
        draw(ax, c, title, True)
        fig.tight_layout()
        fig.savefig(OUT / "figures" / name, dpi=150)

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 9.4))
    for ax, (tau, c) in zip(axes.flat, calib.items()):
        r = silent_and_review(c)
        draw(ax, c, f"{tau:.2f}: silent error {pct(r['silent'])}, review {pct(r['review'])}", False)
    fig.text(.5, .012, f"Images used to CHOOSE the threshold (not the final test), {R.N_DRAWS} draws pooled. Cells: % of each row. Silent error and review assume {100 * P.STRANGER_SHARE:.0f}% strangers.", ha="center", size=9, color="#52514e")
    fig.tight_layout(rect=(0, .03, 1, 1), h_pad=2.5)
    fig.savefig(OUT / "figures" / "eval_3a_four_thresholds.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.7))
    draw(axes[0], before, "Stage 3, before: 0.28", False)
    draw(axes[1], after, f"Stage 3, after: ours (median {chosen:.2f})", False)
    fig.text(.5, .015, f"Final TEST images, 26 registered cows, {R.N_DRAWS} draws pooled. Cells are percentages of each row.", ha="center", size=9, color="#52514e")
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(OUT / "figures" / "eval_3_before_after.png", dpi=150)

    # the "after" matrix alone: the report explains the silent error with it
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    draw(ax, after, f"Final test, our threshold (median {chosen:.2f})", False)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "eval_3_final_test.png", dpi=150)
