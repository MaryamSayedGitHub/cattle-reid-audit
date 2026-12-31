"""Step 4b: what happens when the registered herd grows (fixed threshold)?

Measured: herd size N = 4..28 (42 never-trained cows can be registered, 8 of them and the 8 test-only cows are strangers).
Model:    for larger N we only EXTRAPOLATE with 1-(1-q)^N. It assumes every extra registered cow is an
          independent chance to look like the probe. Real herds (relatives, similar coat patterns) may differ.
"""
import json

import numpy as np

import protocol as P
from load import OUT, load
from run_protocol import N_TEST_STRANGERS

meta, emb, splits, _ = load()
pool = P.make_pool(meta, splits)
A = pool["animals"]
TAU = json.load(open(OUT / "step3_protocol.json"))["final_tau"]["median_of_draws"]
SIZES = [4, 8, 12, 16, 20, 24, 28]
N_DRAWS = 300
res = dict(tau=TAU, sizes=SIZES, draws=N_DRAWS, test_strangers=N_TEST_STRANGERS + len(pool["test_only"]))

acc = {n: dict(fa=[], wrong=[], silent=[], review=[], cv=[]) for n in SIZES}
for i in range(N_DRAWS):
    rng = np.random.default_rng([1, i])
    perm = list(rng.permutation(A))
    T, rest = perm[:N_TEST_STRANGERS] + pool["test_only"], perm[N_TEST_STRANGERS:]
    for n in SIZES:
        R = rest[:n]                      # nested herds: bigger herd = smaller herd + extra cows
        sc = P.score(emb, pool, R, pool["late"], T, ["early", "late"], rng)
        cv = P.curves(sc)
        m = P.at(cv, TAU)
        for k, key in [("fa", "false_accept"), ("wrong", "wrong_known"), ("silent", "silent"), ("review", "review")]:
            acc[n][k].append(m[key])
        acc[n]["cv"].append(cv)

band = lambda x: dict(mean=round(float(np.mean(x)), 4), lo=round(float(np.percentile(x, 2.5)), 4),
                      hi=round(float(np.percentile(x, 97.5)), 4))
res["measured"] = {str(n): {k: band(acc[n][k]) for k in ["fa", "wrong", "silent", "review"]} for n in SIZES}

# threshold that WOULD be needed for a 1% silent error at each herd size (descriptive, in-sample)
need = {}
for n in SIZES:
    mean_cv = {k: np.mean([c[k] for c in acc[n]["cv"]], 0) for k in acc[n]["cv"][0]}
    need[str(n)] = P.choose_tau(mean_cv)
res["tau_needed_for_1pct_silent"] = need

# extrapolation with the independence model, fitted on the measured range (least squares on q)
def fit_q(ns, ys, power):
    qs = np.linspace(1e-5, 0.2, 4000)
    err = [sum((1 - (1 - q) ** (n + power) - y) ** 2 for n, y in zip(ns, ys)) for q in qs]
    return float(qs[int(np.argmin(err))])

ns = np.array(SIZES)
q_fa = fit_q(ns, [res["measured"][str(n)]["fa"]["mean"] for n in SIZES], 0)
q_w = fit_q(ns, [res["measured"][str(n)]["wrong"]["mean"] for n in SIZES], -1)
s = P.STRANGER_SHARE
res["extrapolation_MODEL_ONLY"] = {"q_false_accept": q_fa, "q_wrong_known": q_w, "silent_at_fixed_tau": {}}
for n in (20, 50, 100, 200, 500):
    fa = 1 - (1 - q_fa) ** n
    wr = 1 - (1 - q_w) ** (n - 1)
    res["extrapolation_MODEL_ONLY"]["silent_at_fixed_tau"][str(n)] = dict(
        stranger_false_accept=round(fa, 4), known_wrong=round(wr, 4), silent=round((1 - s) * wr + s * fa, 4))
(OUT / "step4_herd_growth.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))

# ---- figure: measured (solid, band) vs model extrapolation (dashed) ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
mean = [res["measured"][str(n)]["silent"]["mean"] for n in SIZES]
lo = [res["measured"][str(n)]["silent"]["lo"] for n in SIZES]
hi = [res["measured"][str(n)]["silent"]["hi"] for n in SIZES]
ax1.plot(SIZES, mean, "o-", color="tab:red", label="measured (mean)")
ax1.fill_between(SIZES, lo, hi, color="tab:red", alpha=.2, label="95% band over 300 draws")
xs = np.array([28, 50, 100, 200, 500])
ys = [(1 - s) * (1 - (1 - q_w) ** (n - 1)) + s * (1 - (1 - q_fa) ** n) for n in xs]
ax1.plot(xs, ys, "s--", color="gray", label="MODEL extrapolation (not measured)")
ax1.axhline(P.SILENT_TARGET, color="k", ls=":", lw=1)
ax1.set_xscale("log"); ax1.set_yscale("log")
ax1.set_xlabel("registered herd size"); ax1.set_ylabel("silent error (share of passages)")
ax1.set_title(f"Silent error at fixed threshold {TAU}", fontsize=10); ax1.legend(fontsize=7)
ax2.plot(SIZES, [need[str(n)] for n in SIZES], "o-", color="tab:blue")
ax2.set_xlabel("registered herd size"); ax2.set_ylabel("threshold needed for 1% silent error")
ax2.set_title("Bigger herd -> higher threshold (descriptive)", fontsize=10)
fig.tight_layout(); (OUT / "figures").mkdir(exist_ok=True)
fig.savefig(OUT / "figures" / "herd_growth.png", dpi=130)
