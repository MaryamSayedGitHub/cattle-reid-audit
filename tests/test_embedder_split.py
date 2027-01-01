"""The embedder's training and test cows never overlap, the validation folds hold every training cow once, and the test cows are the audit's cows."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "embedder"))
import dataset
import protocol as P


def test_no_cow_is_in_two_groups(kit_data):
    meta, _, splits, trained = kit_data
    s = dataset.split_cows(meta, splits)
    groups = [set(s[k]) for k in ("train", "test")]
    assert [len(g) for g in groups] == [94, 50]
    assert len(set.union(*groups)) == 144 == meta.animal_id.nunique()          # no overlap, no cow forgotten
    pool = P.make_pool(meta, splits)
    assert groups[1] == set(pool["animals"] + pool["test_only"])
    folds = dataset.make_folds(s["train"])
    assert sorted(c for f in folds for c in f) == s["train"]                   # every training cow in exactly one fold
