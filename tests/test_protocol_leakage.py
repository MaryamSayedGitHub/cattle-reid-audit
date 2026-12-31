"""The fair protocol must not leak identity, time or video between gallery, calibration and test (needs the kit)."""
import numpy as np
import pandas as pd
import pytest

import protocol as P


@pytest.fixture(scope="module")
def R(kit_data):
    """run_protocol loads the kit when imported, so it is imported only after kit_data confirmed the kit exists."""
    import run_protocol
    return run_protocol


@pytest.fixture(scope="module")
def pool(kit_data):
    meta, _, splits, _ = kit_data
    return P.make_pool(meta, splits)


def test_pool_contains_only_never_trained_animals_and_no_duplicate_ids(kit_data, pool):
    _, _, splits, _ = kit_data
    assert set(pool["animals"]).isdisjoint(set(splits.animal_id))
    assert {"cow_081", "cow_115"}.isdisjoint(pool["animals"]) and "cow_136" in pool["animals"]    # merged in load.py
    assert len(pool["animals"]) == 42 and len(pool["test_only"]) == 8                  # all 50 cows are used


def test_gallery_is_earlier_than_probes_by_the_gap(kit_data, pool, outputs):
    """Checked against the settings RECORDED in outputs/ (what the report states), not against the code's own constant,
    so the test fails if the code and the reported protocol drift apart."""
    meta = kit_data[0]
    rec = outputs["step3_protocol"]["settings"]
    d = pd.to_datetime(meta.capture_date)
    gal = np.concatenate([pool["gal"][a] for a in pool["animals"]])
    pro = np.concatenate([np.concatenate([pool["early"][a], pool["late"][a]]) for a in pool["animals"]])
    cut = pd.Timestamp(rec["cutoff"])
    assert d.iloc[gal].max() <= cut
    assert (d.iloc[pro].min() - d.iloc[gal].max()).days >= rec["gap_days"]
    assert (d.iloc[np.concatenate([pool["early"][a] for a in pool["animals"]])].max() < pd.Timestamp(P.SPLIT_PROBE))
    assert (d.iloc[np.concatenate([pool["late"][a] for a in pool["animals"]])].min() >= pd.Timestamp(P.SPLIT_PROBE))


def test_gallery_and_probe_videos_are_disjoint(kit_data, pool):
    meta = kit_data[0]
    gal = set(meta.video_id.iloc[np.concatenate([pool["gal"][a] for a in pool["animals"]])])
    pro = set(meta.video_id.iloc[np.concatenate([np.concatenate([pool["early"][a], pool["late"][a]]) for a in pool["animals"]])])
    assert gal.isdisjoint(pro)


def test_roles_are_disjoint_within_a_draw(pool, R):
    d = R.one_draw(pool, 0)
    registered, test_strangers = set(d["R"]), set(d["T"])
    assert registered.isdisjoint(test_strangers)
    assert len(registered) == len(pool["animals"]) - R.N_CAL_STRANGERS - R.N_TEST_STRANGERS
    t = d["tst"]
    assert set(t["animal"][t["known"]]) <= registered            # known probes come only from registered cows
    assert set(t["animal"][~t["known"]]) <= test_strangers       # stranger probes come only from the stranger set
    assert set(t["animal"][~t["known"]]).isdisjoint(registered)
    assert set(pool["test_only"]) <= test_strangers              # the cows with few images are in every test...
    assert set(pool["test_only"]).isdisjoint(d["cal"]["animal"])   # ...and never help to choose the threshold


def test_draws_are_deterministic(pool, R):
    a, b = R.one_draw(pool, 3), R.one_draw(pool, 3)
    assert a["tau"] == b["tau"] and np.array_equal(a["tst"]["best"], b["tst"]["best"])


def test_image_counts_add_up(kit_data, outputs):
    """The image table in the report and README: each period is shared out completely between the three groups."""
    meta, _, splits, _ = kit_data
    c = outputs["step3_protocol"]["image_counts"]
    s = c["first_split"]
    for k, n in c["all_cows"].items():
        for what in ("images", "cows"):
            assert n[what] == sum(s[g][k][what] for g in ("registered", "strangers_to_choose", "strangers_to_test"))
    assert sum(n["images"] for n in c["all_cows"].values()) == (~meta.animal_id.isin(set(splits.animal_id))).sum()
