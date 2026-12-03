"""Unit tests for the metric definitions with hand-computed values (no kit needed)."""
import numpy as np
import pytest

import protocol as P


def make(best, known, correct):
    return dict(best=np.array(best, float), known=np.array(known, bool), correct=np.array(correct, bool))


def test_curves_hand_computed_values():
    # 2 registered-cow probes (one right, one wrong top-1) + 2 stranger probes
    sc = make([0.9, 0.4, 0.7, 0.2], [True, True, False, False], [True, False, False, False])
    cv = P.curves(sc, s=0.05, grid=np.array([0.5]))
    # at tau 0.5: probe1 logged correctly, probe2 sent to a person, stranger 3 wrongly logged, stranger 4 rejected
    assert cv["ok_known"][0] == pytest.approx(0.5)
    assert cv["wrong_known"][0] == pytest.approx(0.0)
    assert cv["unknown_known"][0] == pytest.approx(0.5)
    assert cv["false_accept"][0] == pytest.approx(0.5)
    assert cv["silent"][0] == pytest.approx(0.95 * 0.0 + 0.05 * 0.5)
    assert cv["review"][0] == pytest.approx(0.95 * 0.5 + 0.05 * 0.5)
    assert cv["auto_correct"][0] == pytest.approx(0.95 * 0.5)


def test_silent_error_counts_both_error_types():
    # known cow logged as the WRONG cow, and a stranger logged as a registered cow: both are silent errors
    sc = make([0.9, 0.9], [True, False], [False, False])
    cv = P.curves(sc, s=0.5, grid=np.array([0.5]))
    assert cv["wrong_known"][0] == 1.0 and cv["false_accept"][0] == 1.0
    assert cv["silent"][0] == pytest.approx(1.0)


def test_threshold_is_inclusive():
    sc = make([0.5, 0.1], [True, False], [True, False])                  # one registered cow, one stranger
    assert P.curves(sc, grid=np.array([0.5]))["ok_known"][0] == 1.0     # similarity >= tau is accepted


def test_choose_tau_returns_smallest_threshold_meeting_target():
    grid = np.array([0.3, 0.4, 0.5, 0.6])
    cv = dict(silent=np.array([0.20, 0.05, 0.009, 0.001]))
    assert P.choose_tau(cv, target=0.01, grid=grid) == 0.5
    assert P.choose_tau(cv, target=0.002, grid=grid) == 0.6
    assert P.choose_tau(cv, target=0.0001, grid=grid) == 0.6   # nothing meets it: strictest threshold, never a lenient one


def test_stricter_threshold_never_increases_false_accepts_or_wrong_logs():
    rng = np.random.default_rng(0)
    best = rng.uniform(0, 1, 500); known = rng.random(500) < 0.7; correct = known & (rng.random(500) < 0.9)
    cv = P.curves(make(best, known, correct))
    assert np.all(np.diff(cv["false_accept"]) <= 1e-12)
    assert np.all(np.diff(cv["wrong_known"]) <= 1e-12)
    assert np.all(np.diff(cv["unknown_known"]) >= -1e-12)        # ...and sends more to a person


def test_at_picks_nearest_grid_value():
    cv = P.curves(make([0.9, 0.1], [True, False], [True, False]))
    assert P.at(cv, 0.58)["silent"] == cv["silent"][int(np.argmin(np.abs(P.GRID - 0.58)))]
