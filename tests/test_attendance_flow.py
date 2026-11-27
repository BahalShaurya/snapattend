"""Review rules, saving, reports and the two-photo feedback demo (synthetic)."""
import pytest

from src import attendance as att
from src import db
from src.gallery import Gallery
from src.matcher import AMBER, GREEN, RED, Match
from src.pipeline import analyse
from conftest import FakeEngine, at_similarity, axis, make_face

ROLLS = ["A", "B", "C"]
MATCHES = [Match(1, GREEN, "A", .9, .5, ""), Match(2, AMBER, "B", .4, .2, ""),
           Match(3, RED, None, .1, 0, "")]


def status(outcome):
    return {r.roll_no: (r.status, r.method) for r in outcome.records}


def test_untouched_amber_blocks_confirm():
    outcome = att.resolve_review(ROLLS, MATCHES, {}, {})
    assert any("#2" in e for e in outcome.errors)


def test_only_explicit_picks_are_confirmed():
    outcome = att.resolve_review(ROLLS, MATCHES, {2: "B"}, {})
    assert not outcome.errors
    assert outcome.confirmed == [(2, "B")] and outcome.automatic == [(1, "A")]
    assert status(outcome) == {"A": ("present", "auto"), "B": ("present", "confirmed"),
                               "C": ("absent", "auto")}


def test_claim_and_not_visible():
    outcome = att.resolve_review(ROLLS, MATCHES, {2: att.UNKNOWN},
                                 {"C": 3, "B": att.NOT_VISIBLE})
    assert not outcome.errors
    assert status(outcome)["C"] == ("present", "confirmed")
    assert status(outcome)["B"] == ("present", "manual")


def test_teacher_can_reject_or_override_a_green():
    rejected = att.resolve_review(ROLLS, MATCHES, {1: att.UNKNOWN, 2: "B"}, {})
    assert status(rejected)["A"] == ("absent", "manual") and not rejected.automatic
    claimed = att.resolve_review(ROLLS, MATCHES, {2: "B"}, {"C": 1})
    assert status(claimed)["A"][0] == "absent" and (1, "C") in claimed.confirmed
    moved = att.resolve_review(ROLLS, MATCHES, {2: att.UNKNOWN, 3: "A"}, {})
    assert moved.confirmed == [(3, "A")] and not moved.automatic


@pytest.mark.parametrize("choices, claims", [
    ({2: "B", 3: "B"}, {}),                # one student on two faces
    ({2: "B"}, {"C": 2}),                  # dropdown and claim disagree
    ({2: att.UNKNOWN}, {"B": 3, "C": 3}),  # two students claim one face
    ({2: "B"}, {"C": 99}),                 # no such face
])
def test_conflicts_are_reported(choices, claims):
    assert att.resolve_review(ROLLS, MATCHES, choices, claims).errors


def test_changed_amber_student_can_still_claim():
    assert att.claim_candidates(["C"], MATCHES, {2: att.UNKNOWN}) == ["C", "B"]
    assert att.claim_candidates(["C"], MATCHES, {}) == ["C"]


def test_save_replaces_and_summarises(conn):
    for roll in ROLLS:
        db.upsert_student(conn, roll, roll)
    first = [att.Record(r, "present", "auto") for r in ROLLS]
    att.save_attendance(conn, "2026-01-05", "AIML", first)
    att.save_attendance(conn, "2026-01-05", "AIML",
                        [att.Record(r, "absent", "manual") for r in ROLLS])
    att.save_attendance(conn, "2026-01-06", "AIML", first)
    table = att.fetch_attendance(conn, "AIML")
    assert len(table) == 6
    assert list(att.student_summary(table)["attendance_pct"]) == [50.0] * 3
    assert att.to_csv_bytes(table).decode("utf-8-sig").startswith("date,subject,roll_no")


def test_missed_student_is_auto_matched_after_one_correction(conn, cfg, noise_image):
    """Demo test with synthetic embeddings: photo 1 corrected, photo 2 green."""
    db.upsert_student(conn, "A", "Asha")
    store = Gallery(conn, cfg)
    store.add_enrolment("A", axis(0))
    changed_look = at_similarity(0, 0.2, 1)  # looks unlike the enrolment
    photo1 = FakeEngine([make_face(10, 10, embedding=changed_look)])
    first = analyse(noise_image, photo1, store.load(), ["A"], cfg)
    assert first.matches[0].status == RED and first.absent == ["A"]

    outcome = att.resolve_review(["A"], first.matches, {}, {"A": 1})
    updates = att.confirm_session(conn, cfg, "2026-01-05", "AIML", first.detection,
                                  first.matches, outcome)
    assert updates[0][2].added

    similar_again = 0.9 * changed_look + 0.436 * axis(2)
    photo2 = FakeEngine([make_face(10, 10, embedding=similar_again / 1.0)])
    second = analyse(noise_image, photo2, store.load(), ["A"], cfg)
    assert (second.matches[0].status, second.matches[0].roll_no) == (GREEN, "A")


def test_confirm_refuses_unresolved_review(conn, cfg):
    outcome = att.resolve_review(ROLLS, MATCHES, {}, {})
    with pytest.raises(ValueError):
        att.confirm_session(conn, cfg, "2026-01-05", "AIML", None, MATCHES, outcome)
