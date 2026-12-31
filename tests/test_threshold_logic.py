"""One threshold everywhere, and the tau(N) rule is internally consistent (reads outputs/ after run_all.py)."""
import numpy as np

import protocol as P


def test_final_tau_is_on_the_grid(outputs):
    t = outputs["step3_protocol"]["final_tau"]["median_of_draws"]
    assert P.GRID[0] <= t <= P.GRID[-1] and np.isclose(t, P.GRID[np.argmin(abs(P.GRID - t))])


def test_every_consumer_uses_the_same_final_tau(outputs):
    t = outputs["step3_protocol"]["final_tau"]["median_of_draws"]
    assert outputs["step4_herd_growth"]["tau"] == t
    assert outputs["step8_per_cow_lighting"]["settings"]["tau"] == t
    assert outputs["step9_tau_rule"]["settings"]["fixed_tau"] == t


def test_rule_formula_matches_its_own_table(outputs):
    r = outputs["step9_tau_rule"]["rule"]
    for n, stored in r["table_validated"].items():
        assert round(r["a"] + r["b"] * np.log(int(n)), 2) == stored


def test_rule_agrees_with_the_chosen_threshold_at_herd_20(outputs):
    r = outputs["step9_tau_rule"]["rule"]
    tau_rule = round(r["a"] + r["b"] * np.log(20), 2)
    assert abs(tau_rule - outputs["step3_protocol"]["final_tau"]["median_of_draws"]) < 0.011    # at most one 0.01 grid step


def test_needed_threshold_rises_with_herd_size(outputs):
    need = outputs["step4_herd_growth"]["tau_needed_for_1pct_silent"]
    vals = [need[k] for k in sorted(need, key=int)]
    assert vals == sorted(vals) and vals[-1] > vals[0]


def test_silent_error_at_fixed_tau_grows_with_herd_size(outputs):
    m = outputs["step4_herd_growth"]["measured"]
    s = [m[k]["silent"]["mean"] for k in sorted(m, key=int)]
    assert s[-1] > s[0]


def test_vendor_threshold_accepts_most_strangers(outputs):
    assert outputs["step3_protocol"]["main"]["vendor_threshold_0_28_on_test"]["false_accept"]["median"] > 0.8
