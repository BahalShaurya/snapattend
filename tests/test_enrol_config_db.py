import shutil

import pytest

from src import db
from src.config import DEFAULT_CONFIG, load_config
from src.download_models import install, sha256_of
from src.enroll import enrol_student
from src.identify import expected_roll, rank_students
from src.gallery import Gallery
from conftest import FakeEngine, axis, make_face


def test_config_rejects_bad_values(tmp_path, cfg):
    with pytest.raises(ValueError):
        cfg.with_values(T_LOW=0.9)
    copy = tmp_path / "config.yaml"
    shutil.copy(DEFAULT_CONFIG, copy)
    assert load_config(copy).path("data").parent == tmp_path
    copy.write_text(copy.read_text() + "\ntypo_key: 1\n")
    with pytest.raises(ValueError, match="typo_key"):
        load_config(copy)


def test_database_tables(tmp_path):
    with db.open_db(tmp_path / "sub" / "x.db") as conn:
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"students", "embeddings", "attendance", "update_log"} <= names


def test_enrolment_uses_largest_face_and_warns(conn, cfg, noise_image):
    two = FakeEngine([make_face(0, 0, 50, embedding=axis(1)),
                      make_face(200, 0, 200, embedding=axis(2))])
    report = enrol_student(conn, two, cfg, "1RV01", "Asha", [("a.jpg", noise_image)])
    assert report.stored == 1 and "2 faces" in report.warnings[0]
    assert Gallery(conn, cfg).load()["1RV01"][0][2] == pytest.approx(1.0)
    assert conn.execute("SELECT locked, source FROM embeddings").fetchone()[:] == (1, "enrol")
    again = enrol_student(conn, two, cfg, "1RV01", "Asha", [("a.jpg", noise_image)])
    assert again.stored == 0  # re-running enrolment does not duplicate


def test_enrolment_without_face(conn, cfg, noise_image):
    report = enrol_student(conn, FakeEngine([]), cfg, "X1", "N", [("b.jpg", noise_image)])
    assert report.stored == 0 and "no face" in report.warnings[0]
    assert db.student_names(conn) == {}
    with pytest.raises(ValueError):
        enrol_student(conn, FakeEngine([]), cfg, "../x", "N", [])


def test_identify_ranks_by_similarity(cfg, noise_image):
    engine = FakeEngine([make_face(0, 0, embedding=axis(1))])
    ranking = rank_students(noise_image, engine, {"A": axis(0)[None], "B": axis(1)[None]}, cfg)
    assert ranking[0][0] == "B"
    assert expected_roll("1RV01_selfie.jpg", ["1RV0", "1RV01"]) == "1RV01"


def test_model_checksum_is_enforced(tmp_path):
    bad = tmp_path / "x.zip"
    bad.write_bytes(b"nope")
    with pytest.raises(ValueError, match="Checksum"):
        install(bad, "0" * 64, tmp_path / "m")
    assert len(sha256_of(bad)) == 64
