import numpy as np
import pytest

from src.matcher import (AMBER, GREEN, RED, absent_candidates, assign, match_faces,
                         similarity_matrix)
from conftest import at_similarity, axis


def test_one_to_one_property_holds_on_random_data(cfg):
    rng = np.random.default_rng(7)
    for faces, students in [(1, 1), (3, 10), (12, 4), (20, 20)]:
        for _ in range(25):
            scores = rng.uniform(-0.2, 1.0, (faces, students)).astype(np.float32)
            pairs = assign(scores, cfg.T_LOW)
            assert len(set(pairs.values())) == len(pairs)
            assert all(scores[i, j] >= cfg.T_LOW for i, j in pairs.items())
            assert len(pairs) <= min(faces, students)


def test_two_faces_cannot_both_take_one_student(cfg):
    gallery = {"A": axis(0)[None], "B": axis(1)[None]}
    faces = np.stack([at_similarity(0, 0.9, 5), at_similarity(0, 0.8, 6)])
    scores = similarity_matrix(faces, gallery, ["A", "B"], "max")
    matches = match_faces(scores, ["A", "B"], [True, True], cfg)
    assert [m.roll_no for m in matches] == ["A", None]
    assert matches[1].status == RED
    greedy = match_faces(scores, ["A", "B"], [True, True], cfg, one_to_one=False)
    assert [m.roll_no for m in greedy] == ["A", "A"]


@pytest.mark.parametrize("similarity, status", [
    (0.90, GREEN), (0.45, GREEN), (0.449, AMBER), (0.30, AMBER), (0.299, RED),
])
def test_thresholds_route_correctly(cfg, similarity, status):
    scores = np.array([[similarity, 0.0]], np.float64)
    assert match_faces(scores, ["A", "B"], [True], cfg)[0].status == status


def test_margin_rule_downgrades_to_amber(cfg):
    scores = np.array([[0.70, 0.67]])
    match = match_faces(scores, ["A", "B"], [True], cfg)[0]
    assert (match.status, match.roll_no) == (AMBER, "A")
    assert "margin" in match.reason
    clear = match_faces(np.array([[0.70, 0.60]]), ["A", "B"], [True], cfg)[0]
    assert clear.status == GREEN


def test_negative_margin_after_assignment_is_amber(cfg):
    # Both faces prefer A; the second is pushed to B and must not be green.
    scores = np.array([[0.95, 0.10], [0.80, 0.60]])
    second = match_faces(scores, ["A", "B"], [True, True], cfg)[1]
    assert (second.roll_no, second.status) == ("B", AMBER)
    assert second.margin < 0


def test_low_quality_is_never_green(cfg):
    match = match_faces(np.array([[0.9]]), ["A"], [False], cfg)[0]
    assert match.status == AMBER and "quality" in match.reason


def test_single_enrolled_student(cfg):
    """Demo case: no second student, so the margin rule cannot apply."""
    scores = np.array([[0.8], [0.1]])
    matches = match_faces(scores, ["A"], [True, True], cfg)
    assert [m.status for m in matches] == [GREEN, RED]
    assert absent_candidates(["A"], matches) == []


def test_weak_scores_do_not_distort_assignment(cfg):
    # Unclipped Hungarian would prefer 0.29 + 0.29 over keeping the 0.50 match.
    scores = np.array([[0.50, 0.29], [0.29, 0.00]])
    assert assign(scores, cfg.T_LOW) == {0: 0}


def test_top3_mean_and_empty_gallery(cfg):
    vectors = np.stack([at_similarity(0, s, 3) for s in (1.0, 0.8, 0.6, 0.0)])
    scores = similarity_matrix(axis(0)[None], {"A": vectors}, ["A", "B"], "top3_mean")
    assert scores[0, 0] == pytest.approx(0.8, abs=1e-5)
    assert scores[0, 1] == -1.0


def test_no_faces_means_everyone_absent(cfg):
    scores = similarity_matrix(np.empty((0, 512), np.float32), {}, ["A"], "max")
    assert match_faces(scores, ["A"], [], cfg) == []
    assert absent_candidates(["A"], []) == ["A"]
