import math

import numpy as np
import pytest

from src import metrics
from src.eval_data import load_face_labels, load_ground_truth


def test_confusion_and_rates():
    counts = metrics.confusion({"A", "C"}, {"A": True, "B": True, "C": False, "D": False})
    assert (counts.tp, counts.fp, counts.fn, counts.tn) == (1, 1, 1, 1)
    assert counts.precision == counts.recall == counts.far == 0.5


def test_undefined_rates_are_nan():
    counts = metrics.confusion(set(), {"A": True})
    assert math.isnan(counts.precision) and math.isnan(counts.far) and counts.recall == 0


def test_session_row_and_label_matching():
    assert metrics.session_of("s01_2.jpg") == "s01"
    assert metrics.session_of("class.jpg") == "class"
    assert [metrics.row_of(y, 300) for y in (10, 150, 299)] == ["back", "middle", "front"]
    boxes = [np.array([0, 0, 100, 100]), np.array([60, 0, 160, 100])]
    assert metrics.match_labels(boxes, [(110, 50), (80, 50), (500, 5)]) == {0: 1, 1: 0}


def test_threshold_suggestion():
    c = metrics.Counts
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5]
    counts = [c(2, 1, 0, 1), c(2, 0, 0, 2), c(2, 0, 0, 2), c(2, 0, 0, 2), c(1, 0, 1, 2)]
    value, _ = metrics.suggest_t_high(thresholds, counts, 0.01)
    assert value == 0.3
    assert metrics.suggest_t_high(thresholds, [c(2, 0, 0, 2)] * 5, 0.01)[0] is None
    assert metrics.suggest_t_high(thresholds, [c(2, 0, 0, 0)] * 5, 0.01)[0] is None
    low, _ = metrics.suggest_t_low([0.62, 0.41, 0.55], 0.98, 0.01, 0.5)
    assert low == pytest.approx(0.41)
    assert metrics.suggest_t_low([], 0.98, 0.01, 0.5)[0] is None


def test_csv_loading_errors_are_clear(tmp_path):
    truth = tmp_path / "ground_truth.csv"
    truth.write_text("photo,roll_no,present\np.jpg,A,\n")
    with pytest.raises(ValueError, match="0 or 1"):
        load_ground_truth(truth)
    labels = tmp_path / "face_labels.csv"
    labels.write_text("photo,face_no,x,y,roll_no\np.jpg,1,5,6,\np.jpg,2,7,8,A\n")
    assert [l.roll_no for l in load_face_labels(labels)["p.jpg"]] == ["A"]
