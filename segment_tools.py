"""segment_tools.py: where the people are in an image (Lab 8)."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

MODEL_PATH = Path(__file__).resolve().with_name("human_segmentation_pphumanseg_2023mar.onnx")
_net = None


def person_prob(img: np.ndarray) -> np.ndarray:
    """Return the probability of 'person' at every pixel, from 0.0 to 1.0."""
    global _net
    if _net is None:
        _net = cv2.dnn.readNet(str(MODEL_PATH))

    blob = cv2.dnn.blobFromImage(img, 1 / 127.5, (192, 192), (127.5,) * 3, swapRB=True)
    _net.setInput(blob)
    prob = _net.forward()[0][1]
    return cv2.resize(prob, (img.shape[1], img.shape[0])).astype(np.float32)
