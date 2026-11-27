"""Run the whole evaluation on synthetic embeddings with a known false accept."""
import json

import numpy as np
import pandas as pd

import eval as evaluation
from src.eval_data import FaceLabel
from src.face_engine import Face
from src.images import save_image
from conftest import at_similarity, axis, make_face


class PhotoEngine:
    """Chooses faces by the photo id stored in pixel (0, 0)."""

    def __init__(self, photos):
        self.photos = photos

    def locate(self, image, multi_scale=True):
        return [Face(f.bbox, f.det_score, f.landmarks) for f in self.photos[int(image[0, 0, 0])]]

    def embed(self, image, faces):
        by_corner = {tuple(f.bbox[:2]): f.embedding for f in self.photos[int(image[0, 0, 0])]}
        return [Face(f.bbox, f.det_score, f.landmarks, by_corner[tuple(f.bbox[:2])])
                for f in faces]

    def detect(self, image):
        return self.embed(image, self.locate(image))


def test_full_evaluation(cfg, tmp_path, noise_image):
    changed = at_similarity(0, 0.2, 5)          # student A with a new look
    photos = [
        # s01: A (changed look) and B present
        [make_face(10, 10, embedding=changed),
         make_face(300, 400, embedding=at_similarity(1, 0.8, 6))],
        [make_face(10, 10, embedding=changed * 0.9 + axis(7) * 0.436),
         make_face(300, 400, embedding=at_similarity(1, 0.75, 8))],
        # s02: B absent; a stranger who scores 0.40 against B
        [make_face(10, 10, embedding=at_similarity(0, 0.85, 9)),
         make_face(300, 400, embedding=at_similarity(1, 0.40, 10))],
    ]
    names = ["s01_1.png", "s01_2.png", "s02_1.png"]
    for index, name in enumerate(names):
        image = noise_image.copy()
        image[0, 0] = index
        save_image(tmp_path / "data" / "test_photos" / name, image)
    truth = {names[0]: {"A": True, "B": True}, names[1]: {"A": True, "B": True},
             names[2]: {"A": True, "B": False}}
    labels = {name: [FaceLabel(60, 60, "A"),
                     FaceLabel(350, 450, "B" if i < 2 else "unknown")]
              for i, name in enumerate(names)}
    enrolment = [("A", "Asha", axis(0)), ("B", "Bala", axis(1))]
    evaluator = evaluation.Evaluator(cfg, PhotoEngine(photos), enrolment, truth, labels,
                                     tmp_path / "data" / "test_photos")

    full = evaluator.run(evaluation.Variant("full"))
    frozen = evaluator.run(evaluation.Variant("no_feedback", feedback=False))
    assert full[0].predicted() == {"B"}
    assert full[1].predicted() == {"A", "B"}    # learned from the correction
    assert frozen[1].predicted() == {"B"}

    summary = evaluation.evaluate(evaluator, evaluation.Variant("full"), ["s02"], False)
    results = tmp_path / "results"
    expected = ["per_photo", "overall", "roc", "row_accuracy", "ablations",
                "one_vs_two", "timing", "suggested_overall"]
    assert all((results / f"{name}.csv").is_file() for name in expected)
    assert all((results / f"{name}.png").is_file() for name in
               ["per_photo", "overall", "roc", "pr", "row_accuracy", "ablations", "timing"])
    thresholds = json.loads((results / "thresholds.json").read_text())
    assert thresholds["T_HIGH"] > 0.40          # above the stranger's score
    assert thresholds["tuned_on"] == ["s02_1.png"]
    pairs = pd.read_csv(results / "one_vs_two.csv")
    assert np.allclose(pairs["recall"], [0.5, 1.0])
    assert any("Feedback experiment skipped" in line for line in summary)
    assert (tmp_path / "data").is_dir() and not (tmp_path / cfg.db_path).exists()
