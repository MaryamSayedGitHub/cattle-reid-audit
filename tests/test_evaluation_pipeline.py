"""Confusion matrix and accuracy of the evaluation pipeline on hand-made examples (no kit needed)."""
import pytest

from evaluation_pipeline import accuracy, confusion, rates, silent_and_review


def test_confusion_and_accuracy_hand_example():
    # known: right id, wrong id, below the threshold; unknown: exactly at the threshold (accepted), below it
    c = confusion([0.9, 0.8, 0.3, 0.5, 0.2], [True, True, True, False, False], [True, False, True, False, False], tau=0.5)
    assert c == dict(TP=2, FN=1, FP=1, TN=1, wrong_id=1)
    assert rates(c) == pytest.approx(dict(TP=0.6667, FN=0.3333, FP=0.5, TN=0.5, wrong_id=0.3333), abs=1e-4)
    # known 1/3 right, unknown 1/2 right, overall 2/5, farm mix 0.8 * 1/3 + 0.2 * 1/2
    assert accuracy(c, share=0.2) == pytest.approx(dict(known=0.3333, unknown=0.5, overall=0.4, farm_mix=0.3667, balanced=0.4167), abs=1e-4)
    # silent 0.8 * 1/3 + 0.2 * 1/2 (wrong id, stranger accepted); review 0.8 * 1/3 + 0.2 * 1/2 (known below, stranger rejected)
    assert silent_and_review(c, share=0.2) == pytest.approx(dict(silent=0.3667, review=0.3667), abs=1e-4)


def test_a_test_without_unknown_cows_reports_none_not_a_number():
    c = confusion([0.9, 0.8], [True, True], [True, True], tau=0.5)
    assert rates(c)["TN"] is None and accuracy(c)["unknown"] is None and accuracy(c)["balanced"] is None


def test_roc_points_match_the_four_confusion_matrices(outputs):
    points, matrices = outputs["roc_curve"]["points"], outputs["evaluation_pipeline"]["stage3a_calibration_examples"]
    assert points.keys() == matrices.keys() and len(points) == 4
    for tau, p in points.items():
        assert p["known_accepted"] == matrices[tau]["row_rates"]["TP"] and p["strangers_accepted"] == matrices[tau]["row_rates"]["FP"]
        assert p["silent"] == matrices[tau]["silent"] and p["review"] == matrices[tau]["review"]
