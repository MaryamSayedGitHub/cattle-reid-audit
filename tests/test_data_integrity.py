"""Embedding/index alignment and the key data findings, as regression tests (needs the kit)."""
import numpy as np


def test_embeddings_aligned_with_metadata_and_unit_norm(kit_data):
    meta, emb, splits, _ = kit_data           # load() itself raises if index.csv and metadata.csv disagree
    assert emb.shape[0] == len(meta) == 6751
    assert emb.shape[1] == 256
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-3)
    assert meta.image_id.is_unique


def test_vendor_split_is_image_level_not_animal_level(kit_data):
    """Regression test for the central finding: every vendor test animal is also a training animal."""
    meta, emb, splits, _ = kit_data
    train, test = set(splits[splits.split == "train"].animal_id), set(splits[splits.split == "test"].animal_id)
    assert test <= train and len(test) == 94


def test_never_trained_animals_before_and_after_the_label_fix(kit_data):
    from load import load
    raw, _, splits, _ = load(fix=False)
    assert raw.animal_id.nunique() - splits.animal_id.nunique() == 51            # ids as delivered
    assert kit_data[0].animal_id.nunique() - splits.animal_id.nunique() == 50    # +1 cow_083b, -1 cow_081, -1 cow_115


def test_split_touches_only_cow_083_and_separates_two_cows(kit_data):
    from load import NEW_ID, SPLIT_ID, load
    meta, emb, splits, _ = load(merge=False)
    raw = load(fix=False)[0]
    changed = (meta.animal_id != raw.animal_id).to_numpy()
    assert set(raw.animal_id[changed]) == {SPLIT_ID} and set(meta.animal_id[changed]) == {NEW_ID}
    a, b = emb[(meta.animal_id == SPLIT_ID).to_numpy()], emb[(meta.animal_id == NEW_ID).to_numpy()]
    assert (len(a), len(b)) == (51, 56)
    assert (a @ b.T).mean() < 0.15 and (a @ a.T).mean() > 0.5 and (b @ b.T).mean() > 0.5
    assert SPLIT_ID not in set(splits.animal_id)                                 # the vendor's own test is not affected


def test_merge_changes_only_the_two_duplicate_ids_and_one_image(kit_data):
    from load import load
    before, after = load(merge=False)[0], kit_data[0]
    moved = before.animal_id != after.animal_id
    pairs = set(zip(before.animal_id[moved], after.animal_id[moved]))
    assert pairs == {("cow_081", "cow_136"), ("cow_115", "cow_068"), ("cow_095", "cow_001")}
    assert before.image_id[moved & (before.animal_id == "cow_095")].tolist() == ["img_01714"]
    assert moved.sum() == 17 + 20 + 1


def test_a_video_never_spans_two_dates(kit_data):
    meta = kit_data[0]
    assert (meta.groupby("video_id").capture_date.nunique() == 1).all()    # why a date split is also video-disjoint
