"""Step 9: a threshold RULE tau(herd_size) instead of one number.

python tau_rule.py -> outputs/step9_tau_rule.json, outputs/figures/tau_rule.png

Why: the needed threshold rises with the registered herd size (step 4). A single tau tuned for ~20 cows is
too loose for bigger herds and wastes automation for smaller ones.

How (no tuning on the data it is scored on):
  FIT      per herd size N, pick the smallest tau with silent error <= target on the CALIBRATION window
           (early probes of the herd + 8 calibration strangers), averaged over draws. Fit tau = a + b*ln(N).
  VALIDATE the rule on the TEST window (later probes of the herd + 8 DIFFERENT test strangers + the test-only cows), and compare
           with the single fixed tau of run_protocol.py. NOTE: calibration and validation draws use the same 42 cows
           (different permutations), so this validation is not cow-disjoint; the cow-disjoint check below is the honest one.
  CROSS-CHECK on cows: split the 42 cows into two disjoint halves (21 and 21); fit on one half, evaluate on the other.
Silent-error target and stranger share are parameters (TARGET, S), so a changed requirement = changed argument.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import protocol as P
from load import OUT, final_tau, load

TARGET, S = P.SILENT_TARGET, P.STRANGER_SHARE
SIZES = [4, 8, 12, 16, 20]            # N + 8 cal strangers + 8 test strangers <= 42 cows
N_DRAWS = 300
FIXED = final_tau()                   # the single threshold from run_protocol.py, compared with the rule


def fit_rule(taus_by_n):
    """tau = a + b*ln(N), least squares on the per-size calibration thresholds."""
    n = np.array(sorted(taus_by_n)); t = np.array([taus_by_n[k] for k in n])
    b, a = np.polyfit(np.log(n), t, 1)
    return float(a), float(b)


def tau_for(n, a, b):
    return float(np.clip(np.round(a + b * np.log(n), 2), P.GRID[0], P.GRID[-1]))


def cal_taus(emb, pool, animals, sizes, n_c, n_draws, seed, target=TARGET, s=S):
    """Mean calibration curve over draws -> threshold per herd size (calibration window only)."""
    acc = {n: [] for n in sizes}
    for i in range(n_draws):
        rng = np.random.default_rng([seed, i])
        perm = list(rng.permutation(animals))
        C, rest = perm[:n_c], perm[n_c:]
        for n in sizes:
            sc = P.score(emb, pool, rest[:n], pool["early"], C, ["early", "late"], rng)
            acc[n].append(P.curves(sc, s))
    out = {}
    for n in sizes:
        mean_cv = {k: np.mean([c[k] for c in acc[n]], 0) for k in acc[n][0]}
        out[n] = P.choose_tau(mean_cv, target)
    return out


def evaluate(emb, pool, animals, sizes, n_t, n_draws, seed, rule, s=S, extra=()):
    """Test window + disjoint strangers; rule threshold vs the fixed one, per herd size."""
    res = {n: {"rule": [], "fixed": []} for n in sizes}
    for i in range(n_draws):
        rng = np.random.default_rng([seed, i])
        perm = list(rng.permutation(animals))
        T, rest = perm[:n_t] + list(extra), perm[n_t:]
        for n in sizes:
            sc = P.score(emb, pool, rest[:n], pool["late"], T, ["early", "late"], rng)
            cv = P.curves(sc, s)
            res[n]["rule"].append(P.at(cv, tau_for(n, *rule), P.GRID))
            res[n]["fixed"].append(P.at(cv, FIXED, P.GRID))
    return res


def summ(rows, key):
    x = np.array([r[key] for r in rows])
    return dict(mean=round(float(x.mean()), 4), lo=round(float(np.percentile(x, 2.5)), 4), hi=round(float(np.percentile(x, 97.5)), 4))


if __name__ == "__main__":
    meta, emb, splits, _ = load()
    pool = P.make_pool(meta, splits)
    A = pool["animals"]

    # ---- 1+2. for each silent-error target: fit on calibration window, validate on test window with different
    #      strangers, and cross-check on cow-disjoint halves. 0.5% is a safety-margin variant added AFTER seeing
    #      that the 1% rule overshoots on new cows in the cross-check (disclosed in the report). ----
    sizes_h, reps = [4, 6, 8, 10], 20
    rules, main_all, cross_all = {}, {}, {}
    for tgt in (0.01, 0.005):
        cal = cal_taus(emb, pool, A, SIZES, 8, N_DRAWS, seed=9, target=tgt)
        a, b = fit_rule(cal); rules[tgt] = (a, b, cal)
        ev = evaluate(emb, pool, A, SIZES, 8, N_DRAWS, seed=10, rule=(a, b), extra=pool["test_only"])
        main_all[tgt] = {str(n): dict(tau_cal=cal[n], tau_rule=tau_for(n, a, b),
                         rule={k: summ(ev[n]["rule"], k) for k in ("silent", "review", "auto_correct", "false_accept")},
                         fixed={k: summ(ev[n]["fixed"], k) for k in ("silent", "review", "auto_correct", "false_accept")}) for n in SIZES}
        cross = {n: {"rule": [], "review": [], "fixed": []} for n in sizes_h}
        for r in range(reps):
            rng = np.random.default_rng([11, r]); perm = list(rng.permutation(A))
            F, H = perm[:21], perm[21:]
            ca, cb = fit_rule(cal_taus(emb, pool, F, sizes_h, 4, 60, seed=100 + r, target=tgt))
            ev_h = evaluate(emb, pool, H, sizes_h, 4, 60, seed=200 + r, rule=(ca, cb))
            for n in sizes_h:
                cross[n]["rule"].append(np.mean([x["silent"] for x in ev_h[n]["rule"]]))
                cross[n]["review"].append(np.mean([x["review"] for x in ev_h[n]["rule"]]))
                cross[n]["fixed"].append(np.mean([x["silent"] for x in ev_h[n]["fixed"]]))
        cross_all[tgt] = {str(n): {k: dict(mean=round(float(np.mean(v)), 4), lo=round(float(np.percentile(v, 2.5)), 4),
                          hi=round(float(np.percentile(v, 97.5)), 4)) for k, v in cross[n].items()} for n in sizes_h}
    a, b, cal = rules[0.01]; main = main_all[0.01]; cross_out = cross_all[0.01]
    a5, b5, _ = rules[0.005]

    # ---- 3. how the rule moves with the requirement (a changed requirement = a parameter) ----
    variants = {}
    for tgt, sh in [(0.01, 0.05), (0.005, 0.05), (0.01, 0.20)]:
        c2 = cal_taus(emb, pool, A, SIZES, 8, 100, seed=9, target=tgt, s=sh)
        a2, b2 = fit_rule(c2)
        variants[f"target={tgt},strangers={sh}"] = dict(a=round(a2, 3), b=round(b2, 3), tau={str(n): tau_for(n, a2, b2) for n in (5, 10, 20)})

    table = {str(n): tau_for(n, a, b) for n in (5, 10, 15, 20)}
    beyond = {str(n): tau_for(n, a, b) for n in (28, 50, 100, 200)}
    margin = dict(a=round(a5, 4), b=round(b5, 4), table_validated={str(n): tau_for(n, a5, b5) for n in (5, 10, 15, 20)},
                  validation_on_test_window=main_all[0.005], cow_disjoint_crosscheck=cross_all[0.005])
    out = dict(settings=dict(target=TARGET, stranger_share=S, sizes=SIZES, draws=N_DRAWS, cal_strangers=8, test_strangers=8 + len(pool["test_only"]), fixed_tau=FIXED),
               rule=dict(form="tau = a + b*ln(N), rounded to 0.01", a=round(a, 4), b=round(b, 4), tau_cal_by_size={str(k): v for k, v in cal.items()},
                         validated_range="N = 4..20", table_validated=table, extrapolated_NOT_VALIDATED=beyond),
               validation_on_test_window=main, cow_disjoint_crosscheck=dict(sizes=sizes_h, repeats=reps, silent_error=cross_out),
               requirement_variants=variants, safety_margin_rule_target_0_5pct=margin)
    (OUT / "step9_tau_rule.json").write_text(json.dumps(out, indent=1))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ns = np.array(SIZES); xs = np.linspace(4, 28, 50)
    ax[0].plot(ns, [cal[n] for n in SIZES], "o", label="calibration thresholds")
    ax[0].plot(xs, [a + b * np.log(x) for x in xs], "-", label=f"rule {a:.2f}{b:+.2f}*ln(N)")
    ax[0].axhline(FIXED, color="gray", ls=":", label=f"fixed {FIXED}"); ax[0].axvline(20.5, color="k", ls="--", lw=.8)
    ax[0].set_xlabel("registered herd size N"); ax[0].set_ylabel("threshold"); ax[0].legend(fontsize=7); ax[0].set_title("Threshold rule (right of dashed line: not validated)", fontsize=9)
    for k, c in (("rule", "tab:green"), ("fixed", "tab:red")):
        m = [main[str(n)][k]["silent"] for n in SIZES]
        ax[1].errorbar(ns + (0.3 if k == "rule" else -0.3), [x["mean"] for x in m], yerr=[[x["mean"] - x["lo"] for x in m], [x["hi"] - x["mean"] for x in m]], fmt="o-", color=c, capsize=2, label=k)
    ax[1].axhline(TARGET, color="k", ls=":"); ax[1].set_xlabel("registered herd size N"); ax[1].set_ylabel("silent error on test window"); ax[1].legend(fontsize=8)
    ax[1].set_title("Validation: different time window and strangers", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "figures" / "tau_rule.png", dpi=140)
    for tgt in (0.01, 0.005):
        print("TARGET", tgt, "a,b", [round(x, 3) for x in rules[tgt][:2]])
        for n in SIZES:
            m = main_all[tgt][str(n)]; print(" N", n, "tau", m["tau_rule"], "silent", m["rule"]["silent"]["mean"], "[%.4f,%.4f]" % (m["rule"]["silent"]["lo"], m["rule"]["silent"]["hi"]), "review", m["rule"]["review"]["mean"], "FA", m["rule"]["false_accept"]["mean"])
        print(" cross-check silent (cow-disjoint):", {n: (v["rule"]["mean"], v["review"]["mean"]) for n, v in cross_all[tgt].items()})
