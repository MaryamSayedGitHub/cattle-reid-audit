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


def test_51_animals_never_trained_on(kit_data):
    meta, emb, splits, train_animals = kit_data
    assert meta.animal_id.nunique() - splits.animal_id.nunique() == 51


def test_a_video_never_spans_two_dates(kit_data):
    meta = kit_data[0]
    assert (meta.groupby("video_id").capture_date.nunique() == 1).all()    # why a date split is also video-disjoint
