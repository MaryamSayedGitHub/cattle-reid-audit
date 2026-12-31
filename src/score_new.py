"""Apply the chosen threshold to NEW data: one decision per passage, and the farm numbers when labels exist.

Usage (KIT = folder with data/metadata.csv and embeddings/; vendor files and images are not needed):
  python src/score_new.py                                   # automatic time split of the kit (see below)
  python src/score_new.py --gallery g.csv --probes p.csv    # you say who is registered and what to score
  python src/score_new.py --tau 0.62                        # another threshold
  python src/score_new.py --rule                            # threshold from the herd-size rule tau(N)
  python src/score_new.py --target 0.005 --share 0.2        # changed requirement: re-choose tau on a calibration split

gallery.csv : image_id, animal_id      (the registered herd)
probes.csv  : image_id [, animal_id]   (a probe whose animal_id is not in the gallery is a stranger)

Automatic split (no lists given): windows come from the data's own dates (protocol.auto_windows). Animals are split
at random, BY ANIMAL, into registered cows and strangers. Gallery = up to 10 images per registered cow from the
gallery window; probes = images from the later windows. If vendor/splits.csv exists, animals the model trained on
are left out, as in the main protocol.

Output: outputs/new_decisions.csv (one row per probe) and outputs/new_summary.json.
Intervals: cow-level bootstrap (2000 resamples of animals), the same method as the report.
"""
import argparse
import json
import pathlib

import numpy as np
import pandas as pd

import protocol as P
from load import KIT, OUT, load_embeddings


def decide(emb, gal_idx, gal_lab, probe_idx, tau):
    """Best match over the gallery; logged as that cow if similarity >= tau, else 'unknown'."""
    S = emb[probe_idx] @ emb[gal_idx].T
    best = S.max(1)
    match = np.asarray(gal_lab)[S.argmax(1)]
    return best, match, np.where(best >= tau, match, "unknown")


def summarize(truth, registered, best, match, tau, share, n_boot=2000, seed=0):
    """Farm numbers at tau from labelled probes, with a cow-level bootstrap. truth: true animal of each probe."""
    truth = np.asarray(truth, dtype=str)
    known = np.isin(truth, list(registered))
    acc = best >= tau
    rows = []
    for a in np.unique(truth):
        m = truth == a
        if known[m][0]:
            ok = int((acc & (match == truth))[m].sum()); wrong = int((acc & (match != truth))[m].sum())
            rows.append([m.sum(), ok, wrong, int((~acc)[m].sum()), 0, 0])
        else:
            rows.append([0, 0, 0, 0, m.sum(), int(acc[m].sum())])
    arr = np.array(rows, float)

    def stat(M):
        kn, ok, wrong, unk, sn, fa = M.sum(0)
        fa_rate = fa / sn if sn else np.nan
        wrong_rate = wrong / kn if kn else np.nan
        silent = (1 - share) * wrong_rate + share * (fa_rate if sn else 0)
        review = (1 - share) * unk / kn + share * (1 - fa_rate if sn else 0) if kn else np.nan
        return [silent, review, (1 - share) * ok / kn if kn else np.nan, fa_rate, wrong_rate]

    names = ["silent", "review", "auto_correct", "false_accept", "wrong_known"]
    point = stat(arr)
    rng = np.random.default_rng(seed)
    boots = np.array([stat(arr[rng.integers(0, len(arr), len(arr))]) for _ in range(n_boot)])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    out = {n: dict(point=round(float(p), 4), lo=round(float(l), 4), hi=round(float(h), 4))
           for n, p, l, h in zip(names, point, lo, hi)}
    out["n"] = dict(registered_cows=int((arr[:, 0] > 0).sum()), stranger_cows=int((arr[:, 4] > 0).sum()),
                    registered_probes=int(arr[:, 0].sum()), stranger_probes=int(arr[:, 4].sum()))
    return out


def default_tau():
    f = OUT / "step3_protocol.json"
    return float(json.loads(f.read_text())["final_tau"]["median_of_draws"]) if f.is_file() else 0.60


def rule_tau(n):
    f = OUT / "step9_tau_rule.json"
    if not f.is_file():
        raise SystemExit("--rule needs outputs/step9_tau_rule.json: run run_all.py first")
    r = json.loads(f.read_text())["rule"]
    if not 4 <= n <= 20:
        print(f"WARNING: herd of {n} is outside the validated range 4..20 of the rule")
    return float(np.clip(np.round(r["a"] + r["b"] * np.log(n), 2), P.GRID[0], P.GRID[-1]))


def auto_lists(meta, kit, stranger_frac, seed, g=P.G_DEFAULT):
    splits_f = kit / "vendor" / "splits.csv"
    trained = set(pd.read_csv(splits_f).animal_id) if splits_f.is_file() else set()
    w = P.auto_windows(meta, trained)
    pool = P.make_pool(meta, pd.DataFrame(dict(animal_id=list(trained))), exclude=(), min_late=3, test_only=False,
                       cutoff=w["cutoff"], gap_days=w["gap_days"], probe_split=w["probe_split"])
    A = pool["animals"]
    if len(A) < 4:
        raise SystemExit(f"only {len(A)} animals have images in both windows {w}: too few to evaluate")
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(A))
    n_s = max(1, int(round(stranger_frac * len(A))))
    strangers, herd = perm[:n_s], perm[n_s:]
    gi, gl = P._stack(pool["gal"], herd, g, rng)
    probes = {a: np.concatenate([pool["early"][a], pool["late"][a]]) for a in A}
    # calibration probes = early window, test probes = late window (used only when re-choosing tau)
    return dict(windows=w, herd=herd, strangers=strangers, gal_idx=gi, gal_lab=gl, pool=pool,
                probe_idx=np.concatenate([probes[a] for a in A]),
                excluded_trained=len(trained))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kit", default=str(KIT))
    ap.add_argument("--gallery"); ap.add_argument("--probes")
    ap.add_argument("--tau", type=float); ap.add_argument("--rule", action="store_true")
    ap.add_argument("--target", type=float, help="silent-error target: re-choose tau on the early window")
    ap.add_argument("--share", type=float, default=P.STRANGER_SHARE, help="assumed share of passages that are strangers")
    ap.add_argument("--stranger-frac", type=float, default=0.3, help="auto split: share of animals used as strangers")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    kit = pathlib.Path(args.kit)
    meta, emb = load_embeddings(kit)
    row = {i: k for k, i in enumerate(meta.image_id)}
    info = dict(kit=str(kit), images=len(meta), animals=int(meta.animal_id.nunique()))

    if args.gallery or args.probes:
        if not (args.gallery and args.probes):
            raise SystemExit("give both --gallery and --probes")
        g = pd.read_csv(args.gallery); p = pd.read_csv(args.probes)
        gal_idx = np.array([row[i] for i in g.image_id]); gal_lab = g.animal_id.astype(str).to_numpy()
        probe_idx = np.array([row[i] for i in p.image_id])
        truth = p.animal_id.astype(str).to_numpy() if "animal_id" in p else None
        herd = sorted(set(gal_lab)); info["mode"] = "lists"
    else:
        L = auto_lists(meta, kit, args.stranger_frac, args.seed)
        gal_idx, gal_lab, probe_idx, herd = L["gal_idx"], L["gal_lab"], L["probe_idx"], L["herd"]
        truth = meta.animal_id.astype(str).to_numpy()[probe_idx]
        info.update(mode="auto", windows=L["windows"], registered=len(herd), strangers=len(L["strangers"]),
                    trained_animals_left_out=L["excluded_trained"])

    # ---- threshold ----
    if args.tau is not None:
        tau, how = args.tau, "given with --tau"
    elif args.rule:
        tau, how = rule_tau(len(herd)), f"herd-size rule at N={len(herd)}"
    elif args.target is not None:
        if info["mode"] != "auto":
            raise SystemExit("--target re-chooses tau on a calibration window: use it with the automatic split")
        # calibration = early-window probes (herd) + half of the strangers; scored later on the rest
        pool, rng = L["pool"], np.random.default_rng(args.seed + 1)
        cal_s = L["strangers"][: max(1, len(L["strangers"]) // 2)]
        sc = P.score(emb, pool, herd, pool["early"], cal_s, ["early", "late"], rng)
        tau = P.choose_tau(P.curves(sc, args.share), args.target)
        how = f"re-chosen for silent target {args.target} on early window + {len(cal_s)} calibration strangers"
        test_s = [a for a in L["strangers"] if a not in cal_s]
        keep = np.isin(truth, list(herd)) & np.isin(probe_idx, np.concatenate([pool["late"][a] for a in herd])) \
            | np.isin(truth, test_s)
        probe_idx, truth = probe_idx[keep], truth[keep]
    else:
        tau, how = default_tau(), "final threshold of run_protocol.py"

    best, match, decision = decide(emb, gal_idx, gal_lab, probe_idx, tau)
    OUT.mkdir(exist_ok=True)
    df = pd.DataFrame(dict(image_id=meta.image_id.to_numpy()[probe_idx], best_match=match,
                           similarity=np.round(best, 4), decision=decision))
    if truth is not None:
        df["true_animal"] = truth
    df.to_csv(OUT / "new_decisions.csv", index=False)

    res = dict(info=info, tau=tau, tau_source=how, stranger_share=args.share,
               decisions=dict(logged=int((decision != "unknown").sum()), unknown=int((decision == "unknown").sum())))
    if truth is not None:
        res["farm_numbers"] = summarize(truth, herd, best, match, tau, args.share)
    (OUT / "new_summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"per-passage decisions: {OUT / 'new_decisions.csv'}")


if __name__ == "__main__":
    main()
