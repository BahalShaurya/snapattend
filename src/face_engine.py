"""Face detection (SCRFD) and embedding (ArcFace) from local buffalo_l files."""
from __future__ import annotations

import logging
import os
import warnings
from dataclasses import dataclass, replace
from typing import Protocol

import cv2
import numpy as np

from .config import Config

# Must be set before ONNX Runtime is imported: no telemetry, no network.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"

logger = logging.getLogger(__name__)
# InsightFace calls a scikit-image method that is deprecated but still works.
warnings.filterwarnings("ignore", category=FutureWarning, module=r"insightface\..*")
MODEL_FILES = ("det_10g.onnx", "w600k_r50.onnx")
CLOSEUP_PAD = 0.5  # border added when a face fills the whole frame


@dataclass(frozen=True)
class Face:
    """One detected face in image pixel coordinates."""

    bbox: np.ndarray            # [x1, y1, x2, y2]
    det_score: float
    landmarks: np.ndarray       # 5 x 2: left eye, right eye, nose, mouth corners
    embedding: np.ndarray | None = None  # 512-d, L2-normalised

    @property
    def width(self) -> float:
        return float(self.bbox[2] - self.bbox[0])

    @property
    def area(self) -> float:
        return self.width * float(self.bbox[3] - self.bbox[1])

    @property
    def center(self) -> tuple[float, float]:
        return (float(self.bbox[0] + self.bbox[2]) / 2, float(self.bbox[1] + self.bbox[3]) / 2)

    def shifted(self, dx: float, dy: float) -> "Face":
        """Copy moved by (dx, dy), used to map tile boxes to the full image."""
        return replace(
            self,
            bbox=self.bbox + np.array([dx, dy, dx, dy], dtype=np.float32),
            landmarks=self.landmarks + np.array([dx, dy], dtype=np.float32),
        )


class FaceBackend(Protocol):
    """Interface used by the rest of the app (another model can implement it)."""

    def locate(self, image: np.ndarray, multi_scale: bool = True) -> list[Face]: ...

    def embed(self, image: np.ndarray, faces: list[Face]) -> list[Face]: ...

    def detect(self, image: np.ndarray) -> list[Face]: ...


def l2_normalise(vector: np.ndarray) -> np.ndarray:
    """Scale a vector to unit length."""
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def _providers(use_gpu: bool) -> list[str]:
    import onnxruntime

    if use_gpu:
        if "CUDAExecutionProvider" in onnxruntime.get_available_providers():
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        logger.warning("use_gpu is true but CUDA is unavailable; running on CPU")
    return ["CPUExecutionProvider"]


class FaceEngine:
    """InsightFace buffalo_l loaded strictly from the local model folder."""

    def __init__(self, cfg: Config) -> None:
        model_dir = cfg.path(cfg.model_dir)
        missing = [name for name in MODEL_FILES if not (model_dir / name).is_file()]
        if missing:
            # Fail here so InsightFace never tries to download at runtime.
            raise FileNotFoundError(
                f"Model files {missing} not found in {model_dir}. "
                "Run once with internet: python -m src.download_models"
            )
        from insightface.app import FaceAnalysis  # imported before onnxruntime
        import onnxruntime

        onnxruntime.disable_telemetry_events()
        providers = _providers(cfg.use_gpu)
        self._app = FaceAnalysis(
            name=str(model_dir),
            allowed_modules=["detection", "recognition"],
            providers=providers,
        )
        self._main_size = (cfg.det_size, cfg.det_size)
        self._all_sizes = [(s, s) for s in cfg.det_sizes_extra] + [self._main_size]
        self._app.prepare(
            ctx_id=0 if providers[0] == "CUDAExecutionProvider" else -1,
            det_thresh=cfg.det_thresh,
            det_size=self._all_sizes,
        )

    def locate(self, image: np.ndarray, multi_scale: bool = True) -> list[Face]:
        """Detect faces without computing embeddings."""
        sizes = self._all_sizes if multi_scale else [self._main_size]
        faces = self._run_detector(image, sizes)
        if faces or not multi_scale:
            return faces
        # Very close selfies are missed by the detector; retry with a border.
        pad = int(CLOSEUP_PAD * max(image.shape[:2]))
        padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        return [face.shifted(-pad, -pad) for face in self._run_detector(padded, sizes)]

    def _run_detector(self, image: np.ndarray, sizes: list[tuple[int, int]]) -> list[Face]:
        boxes, points = self._app.det_model.detect(image, input_size=sizes)
        return [
            Face(
                bbox=np.asarray(box[:4], dtype=np.float32),
                det_score=float(box[4]),
                landmarks=np.asarray(kps, dtype=np.float32),
            )
            for box, kps in zip(boxes, points if points is not None else [])
        ]

    def embed(self, image: np.ndarray, faces: list[Face]) -> list[Face]:
        """Attach an L2-normalised ArcFace embedding to each face."""
        from insightface.utils import face_align

        model = self._app.models["recognition"]
        result = []
        for face in faces:
            crop = face_align.norm_crop(
                image, landmark=face.landmarks, image_size=model.input_size[0]
            )
            result.append(replace(face, embedding=l2_normalise(model.get_feat(crop))))
        return result

    def detect(self, image: np.ndarray) -> list[Face]:
        """Detect faces and embed them."""
        return self.embed(image, self.locate(image))
