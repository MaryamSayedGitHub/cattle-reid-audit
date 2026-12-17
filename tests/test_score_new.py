"""score_new.py on a hand-made example (no kit needed)."""
import numpy as np
import pytest

from score_new import decide, summarize


def unit(v):
    v = np.array(v, float)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_decide_and_summarize_hand_example():
    # gallery: cow_a along x, cow_b along y. Probes: a (close to a), b (close to a: wrong cow), stranger (far), stranger (close to b)
    emb = unit([[1, 0, 0], [0, 1, 0],
                [0.95, 0.05, 0], [0.9, 0.3, 0], [0, 0, 1], [0.1, 0.9, 0]])
    best, match, decision = decide(emb, [0, 1], ["cow_a", "cow_b"], [2, 3, 4, 5], tau=0.6)
    assert list(decision) == ["cow_a", "cow_a", "unknown", "cow_b"]
    r = summarize(["cow_a", "cow_b", "cow_s1", "cow_s2"], {"cow_a", "cow_b"}, best, match, 0.6, share=0.5, n_boot=50)
    assert r["wrong_known"]["point"] == pytest.approx(0.5)      # cow_b logged as cow_a
    assert r["false_accept"]["point"] == pytest.approx(0.5)     # one of two strangers accepted
    assert r["silent"]["point"] == pytest.approx(0.5 * 0.5 + 0.5 * 0.5)
    assert r["n"] == dict(registered_cows=2, stranger_cows=2, registered_probes=2, stranger_probes=2)
