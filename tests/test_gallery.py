import numpy as np
import pytest

from src import db
from src.gallery import Gallery
from conftest import at_similarity, axis


@pytest.fixture
def gallery(conn, cfg):
    db.upsert_student(conn, "A", "Asha")
    store = Gallery(conn, cfg)
    store.add_enrolment("A", axis(0))
    return store


def ids(conn, where="1"):
    return [r["id"] for r in conn.execute(f"SELECT id FROM embeddings WHERE {where} ORDER BY id")]


def test_enrolment_is_locked_and_never_evicted(gallery, conn):
    gallery.add_enrolment("A", axis(1))
    locked = ids(conn, "locked = 1")
    for i in range(2, 12):
        assert gallery.add_confirmed("A", axis(i)).added
    assert ids(conn, "locked = 1") == locked
    assert len(ids(conn, "locked = 0")) == 3


def test_oldest_policy(conn, cfg):
    db.upsert_student(conn, "A", "Asha")
    store = Gallery(conn, cfg.with_values(evict_policy="oldest"))
    added = [store.add_confirmed("A", axis(i)).embedding_id for i in range(3)]
    result = store.add_confirmed("A", axis(3))
    assert result.evicted_id == added[0]


def test_redundant_policy_evicts_the_most_similar(gallery, conn):
    keep = gallery.add_confirmed("A", axis(5)).embedding_id
    twin_a = gallery.add_confirmed("A", at_similarity(9, 0.95, 10)).embedding_id
    twin_b = gallery.add_confirmed("A", axis(9)).embedding_id
    result = gallery.add_confirmed("A", axis(7))
    assert result.evicted_id in (twin_a, twin_b)
    assert keep in ids(conn)


def test_near_identical_is_skipped(gallery, conn):
    result = gallery.add_confirmed("A", at_similarity(0, 0.99, 4))
    assert not result.added and "near-identical" in result.reason
    assert len(ids(conn)) == 1


def test_every_add_and_evict_is_logged(gallery, conn):
    for i in range(1, 6):
        gallery.add_confirmed("A", axis(i))
    log = conn.execute("SELECT action, by FROM update_log").fetchall()
    assert sum(r["action"] == "add" for r in log) == 6
    assert sum(r["action"] == "evict" for r in log) == 2
    assert {r["by"] for r in log} == {"enrolment", "teacher"}


@pytest.mark.parametrize("enabled, similarity, quality, added", [
    (False, 0.9, True, False), (True, 0.54, True, False),
    (True, 0.56, False, False), (True, 0.56, True, True),
])
def test_auto_update_rules(conn, cfg, enabled, similarity, quality, added):
    db.upsert_student(conn, "A", "Asha")
    store = Gallery(conn, cfg.with_values(auto_update=enabled))
    assert store.add_auto("A", axis(2), similarity, quality).added is added


def test_vectors_are_stored_normalised(conn, cfg):
    db.upsert_student(conn, "A", "Asha")
    store = Gallery(conn, cfg)
    store.add_enrolment("A", axis(0) * 12.5)
    assert np.linalg.norm(store.load()["A"][0]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        store.add_enrolment("A", np.zeros(512))
    with pytest.raises(ValueError):
        store.add_enrolment("A", np.ones(128))
