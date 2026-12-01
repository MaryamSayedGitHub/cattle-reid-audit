"""Step 6: is the result stable when the time windows change? (threshold and error rates)"""
import json

import protocol as P
import run_protocol as R
from load import OUT

# (label, gallery cutoff, gap days, date where probes switch from calibration window to test window)
CONFIGS = [("main", "2020-02-16", 5, "2020-03-01"),
           ("earlier cutoff", "2020-02-13", 5, "2020-03-01"),
           ("later cutoff", "2020-02-19", 5, "2020-03-02"),
           ("longer gap", "2020-02-16", 9, "2020-03-02"),
           ("probe split earlier", "2020-02-16", 5, "2020-02-27")]
orig = (P.CUTOFF, P.GAP_DAYS, P.SPLIT_PROBE)
out = {}
for name, cut, gap, split in CONFIGS:
    P.CUTOFF, P.GAP_DAYS, P.SPLIT_PROBE = cut, gap, split
    pool = P.make_pool(R.meta, R.splits)
    herd = len(pool["animals"]) - R.N_CAL_STRANGERS - R.N_TEST_STRANGERS
    if herd < 6:
        out[name] = dict(skipped="pool too small", pool=len(pool["animals"])); continue
    r = R.run(n=200)
    out[name] = dict(cutoff=cut, gap=gap, probe_split=split, pool=r["n_pool"], herd=r["herd_size"],
                     tau_median=r["tau_per_draw"]["median"], tau_range=[r["tau_per_draw"]["lo"], r["tau_per_draw"]["hi"]],
                     silent=r["animal_bootstrap"]["silent"], review=r["animal_bootstrap"]["review"],
                     auto_correct=r["animal_bootstrap"]["auto_correct"], false_accept=r["animal_bootstrap"]["false_accept"])
P.CUTOFF, P.GAP_DAYS, P.SPLIT_PROBE = orig
(OUT / "step6_robustness.json").write_text(json.dumps(out, indent=2))
for k, v in out.items():
    if "skipped" in v: print(f"{k:20s} skipped ({v})"); continue
    print(f"{k:20s} pool={v['pool']:2d} herd={v['herd']:2d} tau={v['tau_median']:.2f} {v['tau_range']} "
          f"silent={v['silent']['point']*100:.2f}% [{v['silent']['lo']*100:.2f},{v['silent']['hi']*100:.2f}] "
          f"review={v['review']['point']*100:.1f}% auto_ok={v['auto_correct']['point']*100:.1f}% FA_stranger={v['false_accept']['point']*100:.1f}%")
