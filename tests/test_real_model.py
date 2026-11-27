"""Smoke test with the real models on InsightFace's bundled sample photo.

It checks wiring (detect, embed, enrol, match, tiling). It is NOT an accuracy
measurement: the probe images are altered copies of the enrolment image.
Skipped when the model files are not installed.
"""
import cv2
import pytest

from src import db
from src.config import load_config
from src.enroll import enrol_student
from src.face_engine import MODEL_FILES, FaceEngine
from src.gallery import Gallery
from src.matcher import GREEN, RED
from src.pipeline import analyse, find_faces

CFG = load_config()
pytestmark = pytest.mark.skipif(
    not all((CFG.path(CFG.model_dir) / name).is_file() for name in MODEL_FILES),
    reason="model files not installed",
)


@pytest.fixture(scope="module")
def engine():
    return FaceEngine(CFG)


@pytest.fixture(scope="module")
def sample():
    from insightface.data import get_image

    return get_image("t1")


def crop(image, face, pad=0.6):
    x0, y0, x1, y1 = face.bbox
    px, py = pad * (x1 - x0), pad * (y1 - y0)
    return image[max(int(y0 - py), 0):int(y1 + py), max(int(x0 - px), 0):int(x1 + px)]


def test_detects_and_embeds_all_faces(engine, sample):
    for tiling in (True, False):
        detection = find_faces(sample, engine, CFG, tiling)
        assert len(detection.faces) == 6
        assert all(f.embedding.shape == (512,) for f in detection.faces)


def test_close_up_face_is_found(engine, sample):
    face = engine.detect(sample)[0]
    tight = crop(sample, face, pad=0.0)
    assert engine.detect(cv2.resize(tight, None, fx=8, fy=8))


def test_enrolled_people_green_others_not(engine, sample, conn):
    faces = find_faces(sample, engine, CFG).faces
    enrolled = {"S1": faces[1], "S2": faces[2], "S3": faces[5]}
    for roll, face in enrolled.items():
        enrol_student(conn, engine, CFG, roll, roll, [("x", crop(sample, face))])
    darker = cv2.convertScaleAbs(sample, alpha=0.8, beta=5)
    result = analyse(darker, engine, Gallery(conn, CFG).load(), sorted(enrolled), CFG)
    by_face = {i: m for i, m in enumerate(result.matches)}
    assert [by_face[i].roll_no for i in (1, 2, 5)] == ["S1", "S2", "S3"]
    assert all(by_face[i].status == GREEN for i in (1, 2, 5))
    assert all(by_face[i].status == RED for i in (0, 3, 4))
    assert result.absent == []
