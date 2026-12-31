"""Step 3+4: run the fair open-set protocol many times and report numbers with uncertainty.

python run_protocol.py        -> outputs/step3_protocol.json + figures
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import protocol as P
from load import OUT, load

N_DRAWS = 500
N_CAL_STRANGERS = 8
N_TEST_STRANGERS = 8
VENDOR_TAU = 0.28

meta, emb, splits, _ = load()


def one_draw(pool, i, s=P.STRANGER_SHARE, target=P.SILENT_TARGET, G=P.G_DEFAULT):
    """One random split. The cows in pool["test_only"] cannot be registered: they join the test strangers of every split
    and never take part in choosing the threshold."""
    rng = np.random.default_rng([0, i])
    perm = list(rng.permutation(pool["animals"]))
    k = N_CAL_STRANGERS + N_TEST_STRANGERS
    C, T, R = perm[:N_CAL_STRANGERS], perm[N_CAL_STRANGERS:k] + pool["test_only"], perm[k:]
    cal = P.score(emb, pool, R, pool["early"], C, ["early", "late"], rng, G)
    tst = P.score(emb, pool, R, pool["late"], T, ["early", "late"], rng, G)
    cv_cal, cv_tst = P.curves(cal, s), P.curves(tst, s)
    return dict(R=R, T=T, cal=cal, tst=tst, cv_cal=cv_cal, cv_tst=cv_tst,
                tau=P.choose_tau(cv_cal, target))


def band(x):
    x = np.asarray(x, float)
    return dict(median=round(float(np.median(x)), 4), lo=round(float(np.percentile(x, 2.5)), 4),
                hi=round(float(np.percentile(x, 97.5)), 4))


def run(exclude=P.EXCLUDE_DEFAULT, s=P.STRANGER_SHARE, n=N_DRAWS, collect=False, meta_=None, pool=None):
    pool = pool or P.make_pool(meta if meta_ is None else meta_, splits, exclude)
    rows = {k: [] for k in ["tau", "silent", "review", "auto_correct", "ok_known", "wrong_known",
                            "false_accept", "v_silent", "v_review", "v_false_accept", "v_wrong_known"]}
    per_animal = {a: dict(kn=0, ok=0, wrong=0, unk=0, sn=0, fa=0) for a in pool["animals"] + pool["test_only"]}
    cal_curves, tst_curves, known_scores, stranger_scores = [], [], [], []
    for i in range(n):
        d = one_draw(pool, i, s)
        m = P.at(d["cv_tst"], d["tau"])
        v = P.at(d["cv_tst"], VENDOR_TAU)
        rows["tau"].append(d["tau"])
        for k in ["silent", "review", "auto_correct", "ok_known", "wrong_known", "false_accept"]:
            rows[k].append(m[k])
        rows["v_silent"].append(v["silent"]); rows["v_review"].append(v["review"])
        rows["v_false_accept"].append(v["false_accept"]); rows["v_wrong_known"].append(v["wrong_known"])
        # per-animal outcomes at this draw's own threshold (for the animal-level bootstrap)
        t = d["tst"]; acc = t["best"] >= d["tau"]
        for a in np.unique(t["animal"]):
            msk = t["animal"] == a
            pa = per_animal[a]
            if t["known"][msk][0]:
                pa["kn"] += int(msk.sum()); pa["ok"] += int((acc & t["correct"])[msk].sum())
                pa["wrong"] += int((acc & ~t["correct"])[msk].sum()); pa["unk"] += int((~acc)[msk].sum())
            else:
                pa["sn"] += int(msk.sum()); pa["fa"] += int(acc[msk].sum())
        if collect:
            cal_curves.append(d["cv_cal"]); tst_curves.append(d["cv_tst"])
            known_scores.append(t["best"][t["known"]]); stranger_scores.append(t["best"][~t["known"]])
    out = dict(n_pool=len(pool["animals"]), n_test_only=len(pool["test_only"]),
               herd_size=len(pool["animals"]) - N_CAL_STRANGERS - N_TEST_STRANGERS,
               tau_per_draw=band(rows["tau"]),
               procedure_on_test={k: band(rows[k]) for k in ["silent", "review", "auto_correct", "ok_known",
                                                             "wrong_known", "false_accept"]},
               vendor_threshold_0_28_on_test={k[2:]: band(rows[k]) for k in
                                              ["v_silent", "v_review", "v_false_accept", "v_wrong_known"]})
    # --- animal-level (cluster) bootstrap of the pooled outcomes ---
    A = list(per_animal)
    arr = np.array([[per_animal[a][k] for k in ["kn", "ok", "wrong", "unk", "sn", "fa"]] for a in A], float)
    rng = np.random.default_rng(123)
    boots = []
    for _ in range(2000):
        x = arr[rng.integers(0, len(A), len(A))].sum(0)
        kn, ok, wrong, unk, sn, fa = x
        if kn == 0 or sn == 0:
            continue
        boots.append([(1 - s) * wrong / kn + s * fa / sn, (1 - s) * unk / kn + s * (1 - fa / sn),
                      (1 - s) * ok / kn, fa / sn, wrong / kn])
    boots = np.array(boots)
    tot = arr.sum(0)
    names = ["silent", "review", "auto_correct", "false_accept", "wrong_known"]
    point = [(1 - s) * tot[2] / tot[0] + s * tot[5] / tot[4], (1 - s) * tot[3] / tot[0] + s * (1 - tot[5] / tot[4]),
             (1 - s) * tot[1] / tot[0], tot[5] / tot[4], tot[2] / tot[0]]
    out["animal_bootstrap"] = {nm: dict(point=round(float(p), 4), lo=round(float(np.percentile(boots[:, j], 2.5)), 4),
                                         hi=round(float(np.percentile(boots[:, j], 97.5)), 4))
                               for j, (nm, p) in enumerate(zip(names, point))}
    if collect:
        return out, dict(cal=cal_curves, tst=tst_curves, known=np.concatenate(known_scores),
                         stranger=np.concatenate(stranger_scores), tau=rows["tau"])
    return out


def image_counts(pool):
    """Images and cows (never-trained) per period, the same in every split, and who holds and uses them in the first split."""
    day = pd.to_datetime(meta.capture_date)
    cut, p0, p1 = pd.Timestamp(P.CUTOFF), pd.Timestamp(P.CUTOFF) + pd.Timedelta(days=P.GAP_DAYS), pd.Timestamp(P.SPLIT_PROBE)
    parts = {"registration": day <= cut, "gap": (day > cut) & (day < p0), "choosing": (day >= p0) & (day < p1), "test": day >= p1}
    def count(cows):
        rows = {k: meta.animal_id[v & meta.animal_id.isin(cows)] for k, v in parts.items()}
        return {k: dict(images=len(r), cows=int(r.nunique())) for k, r in rows.items()}

    def used(part, known):
        a = d[part]["animal"][d[part]["known"] == known]
        return dict(images=len(a), cows=len(set(a)))

    d = one_draw(pool, 0)
    groups = {"registered": d["R"], "strangers_to_choose": sorted(set(d["cal"]["animal"][~d["cal"]["known"]])), "strangers_to_test": d["T"]}
    return dict(all_cows=count(pool["animals"] + pool["test_only"]),
                first_split=dict({g: count(c) for g, c in groups.items()}, tau=d["tau"], used=dict(
                    registration=dict(registered=dict(images=len(d["tst"]["gal_idx"]), cows=len(d["R"])), strangers=dict(images=0, cows=0)),
                    choosing=dict(registered=used("cal", True), strangers=used("cal", False)),
                    test=dict(registered=used("tst", True), strangers=used("tst", False)))))


if __name__ == "__main__":
    res = {"settings": dict(cutoff=P.CUTOFF, gap_days=P.GAP_DAYS, probe_split=P.SPLIT_PROBE, draws=N_DRAWS,
                            gallery_images=P.G_DEFAULT, probe_cap=P.PROBE_CAP, stranger_share=P.STRANGER_SHARE,
                            silent_target=P.SILENT_TARGET, excluded=list(P.EXCLUDE_DEFAULT),
                            cal_strangers=N_CAL_STRANGERS, test_strangers=N_TEST_STRANGERS)}
    main, aux = run(collect=True)
    res["main"] = main

    # ---- sensitivity: ids not merged / different stranger traffic share ----
    # what if the farm says cow_068 / cow_115 and cow_081 / cow_136 are different cows? Then nothing is merged:
    # cow_115 stays in the pool, cow_081 (no gallery) and cow_136 (no later images) are strangers in the test.
    res["sensitivity_without_merging"] = run(meta_=load(merge=False)[0])
    for s in (0.01, 0.10):
        res[f"sensitivity_stranger_share_{s}"] = run(s=s, n=200)

    # ---- how many enrolment images are needed? (threshold-free: rank-1 among registered, AUROC) ----
    pool = P.make_pool(meta, splits)
    res["image_counts"] = image_counts(pool)
    g_res = {}
    for G in (1, 3, 5, 10, 20):
        r1, au = [], []
        for i in range(100):
            d = one_draw(pool, i, G=G)
            t = d["tst"]
            r1.append(t["correct"][t["known"]].mean())
            au.append(roc_auc_score(t["known"], t["best"]))
        g_res[str(G)] = dict(rank1_known=band(r1), auc_known_vs_stranger=band(au))
    res["enrolment_images_sweep"] = g_res

    # ---- final threshold: the procedure applied to the mean calibration curve over all draws ----
    mean_cal = {k: np.mean([c[k] for c in aux["cal"]], 0) for k in aux["cal"][0]}
    # method="lower": with an even number of draws the median is one of the draws, so it stays on the grid
    res["final_tau"] = dict(median_of_draws=float(np.percentile(aux["tau"], 50, method="lower")),
                            from_mean_calibration_curve=P.choose_tau(mean_cal),
                            iqr=[float(np.percentile(aux["tau"], 25)), float(np.percentile(aux["tau"], 75))])
    # threshold trade-off table (full herd): mean of the test-window curves over all draws, at fixed thresholds
    mean_t = {k: np.mean([c[k] for c in aux["tst"]], 0) for k in aux["tst"][0]}
    res["fixed_tau_table_herd20_mean_over_draws"] = {
        str(t): {k: round(P.at(mean_t, t)[k], 4) for k in ("silent", "review", "auto_correct", "false_accept")}
        for t in sorted({0.50, 0.55, 0.58, 0.60, 0.62, 0.65, 0.70, res["final_tau"]["median_of_draws"]})}
    (OUT / "step3_protocol.json").write_text(json.dumps(res, indent=2))

    # ---- figures ----
    (OUT / "figures").mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.linspace(0, 1, 60)
    ax.hist(aux["stranger"], bins, alpha=.6, density=True, label="unregistered cow (stranger)")
    ax.hist(aux["known"], bins, alpha=.6, density=True, label="registered cow")
    ax.axvline(VENDOR_TAU, color="r", ls="--", label="vendor threshold 0.28")
    ax.axvline(res["final_tau"]["median_of_draws"], color="k", ls="-", label="our threshold")
    ax.set_xlabel("best cosine similarity to the registered herd"); ax.set_ylabel("density")
    ax.legend(fontsize=8); ax.set_title("Score separation on never-trained cows (test windows)")
    fig.tight_layout(); fig.savefig(OUT / "figures" / "score_separation.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    for key, lab, c in [("silent", "silent error (wrong cow logged)", "tab:red"),
                        ("review", "sent to a person (unknown)", "tab:blue")]:
        arr = np.array([cv[key] for cv in aux["tst"]])
        ax.plot(P.GRID, np.median(arr, 0), color=c, label=lab)
        ax.fill_between(P.GRID, np.percentile(arr, 2.5, 0), np.percentile(arr, 97.5, 0), color=c, alpha=.2)
    ax.axvline(VENDOR_TAU, color="r", ls="--"); ax.axvline(res["final_tau"]["median_of_draws"], color="k")
    ax.axhline(P.SILENT_TARGET, color="gray", ls=":")
    ax.set_yscale("log"); ax.set_ylim(1e-3, 1); ax.set_xlabel("threshold"); ax.set_ylabel("share of passages")
    ax.legend(fontsize=8); ax.set_title("Trade-off vs threshold (median and 95% band over 500 draws)")
    fig.tight_layout(); fig.savefig(OUT / "figures" / "threshold_tradeoff.png", dpi=130); plt.close(fig)
    print(json.dumps(res, indent=2))
