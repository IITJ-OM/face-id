"""Basic smoke tests for face_model (requires insightface models)."""

import pytest
import numpy as np
import cv2
from src.face_search.face_model import FaceModel

def test_analyze_no_image():
    fm = FaceModel()
    fm.prepare()
    res = fm.analyze(None)
    assert isinstance(res, list)
