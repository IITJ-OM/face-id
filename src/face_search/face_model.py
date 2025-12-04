"""FaceAnalysis wrapper using insightface.app.FaceAnalysis."""

from __future__ import annotations

from typing import Any, List, Optional
import logging
import numpy as np

logger = logging.getLogger(__name__)

try:
    from insightface.app import FaceAnalysis  # type: ignore
    INSIGHTFACE_AVAILABLE = True
except Exception as exc:  # pragma: no cover - import-time guard
    FaceAnalysis = None  # type: ignore
    INSIGHTFACE_AVAILABLE = False
    logger.exception("insightface FaceAnalysis import failed: %s", exc)


class FaceModel:
    """
    High-level wrapper around InsightFace FaceAnalysis.

    Example:
        fm = FaceModel(ctx_id=-1, det_size=(640, 640))
        faces = fm.analyze(img)  # list of Face objects
    """

    def __init__(self, ctx_id: int = -1, det_size: tuple[int, int] = (640, 640), providers: Optional[list] = None):
        if not INSIGHTFACE_AVAILABLE:
            raise RuntimeError("insightface FaceAnalysis not available in environment.")
        self.ctx_id = ctx_id
        self.det_size = det_size
        self.providers = providers or ["CPUExecutionProvider"]
        self._fa: Optional[FaceAnalysis] = None
        self._prepared = False

    def prepare(self) -> None:
        """Instantiate and prepare FaceAnalysis (will download model files if missing)."""
        if self._prepared:
            return
        self._fa = FaceAnalysis(providers=self.providers)
        # Many versions accept det_size param; this is robust across InsightFace versions.
        self._fa.prepare(ctx_id=self.ctx_id, det_size=self.det_size)
        self._prepared = True
        logger.info("FaceAnalysis prepared (ctx_id=%s det_size=%s providers=%s)", self.ctx_id, self.det_size, self.providers)

    def analyze(self, img: Any) -> List[Any]:
        """
        Analyze an image and return a list of Face objects.
        Returns empty list on failure or no faces.
        """
        if not self._prepared:
            self.prepare()
        try:
            faces = self._fa.get(img)  # type: ignore[call-arg]
            if not faces:
                return []
            for f in faces:
                if getattr(f, "embedding", None) is not None:
                    f.embedding = np.asarray(f.embedding, dtype=np.float32)
            return faces
        except AssertionError as ae:
            logger.warning("AssertionError in analyze(): %s", ae)
            return []
        except Exception as exc:
            logger.exception("Unexpected error in analyze(): %s", exc)
            return []
