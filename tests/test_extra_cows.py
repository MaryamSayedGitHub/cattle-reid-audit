"""extra_cows.py: own dates per cow, and the promise that the main protocol is not touched (needs the kit)."""
import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def X(kit_data):
    import extra_cows          # loads the kit when imported
    return extra_cows


def test_own_windows_keep_the_gap_and_the_minimum_images(X):
    days = ["2020-02-22"] * 5 + ["2020-02-24"] * 4 + ["2020-02-27"] * 3 + ["2020-03-01"] * 3
    meta = pd.DataFrame(dict(animal_id="cow_x", capture_date=days))
    gal, early, late = X.own_windows(meta, "cow_x")
    assert list(gal) == [0, 1, 2, 3, 4]                      # first day with 5 images
    assert list(early) == [9, 10, 11] and list(late) == [12, 13, 14]    # 24 Feb falls in the 5-day gap and is not used
    assert X.own_windows(meta.iloc[:9].reset_index(drop=True), "cow_x") is None      # nothing after the gap


def test_left_out_cows_have_no_part_in_the_main_protocol(X, kit_data, outputs):
    meta, _, splits, _ = kit_data
    pool = X.P.make_pool(meta, splits)
    rows = outputs["step10_extra_cows"]["left_out"]
    assert len(rows) == 13 and {r["cow"] for r in rows}.isdisjoint(pool["animals"])
    ex = X.with_strangers(meta, pool, ["cow_009", "cow_051"])
    d = X.R.one_draw(ex, 0)
    assert {"cow_009", "cow_051"}.isdisjoint(d["R"])
    assert set(np.unique(d["cal"]["animal"][~d["cal"]["known"]])).isdisjoint(d["tst"]["animal"][~d["tst"]["known"]])
    assert outputs["step10_extra_cows"]["main"]["tau"]["median"] == outputs["step3_protocol"]["main"]["tau_per_draw"]["median"]
