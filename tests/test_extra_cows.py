"""The 13 cows with few images: each has one role, and the first version of the protocol can still be reproduced."""
import protocol as P


def test_every_never_trained_cow_is_used_once(kit_data):
    meta, _, splits, _ = kit_data
    pool = P.make_pool(meta, splits)
    assert set(pool["animals"]).isdisjoint(pool["test_only"])
    assert set(pool["animals"]) | set(pool["test_only"]) == set(meta.animal_id) - set(splits.animal_id)


def test_first_version_left_out_the_13_cows_of_the_report(kit_data, outputs):
    meta, _, splits, _ = kit_data
    pool, strict = P.make_pool(meta, splits), P.make_pool(meta, splits, min_late=3, test_only=False)
    rows = outputs["step10_extra_cows"]["cows"]
    assert len(strict["animals"]) == 37 and strict["test_only"] == []
    assert {r["cow"] for r in rows} == set(pool["animals"] + pool["test_only"]) - set(strict["animals"]) and len(rows) == 13
    assert {r["cow"] for r in rows if r["role"] == "test stranger"} == set(pool["test_only"])
