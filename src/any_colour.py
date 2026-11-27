# Owner: Karim
"""Part 6 — Any colour: live Cloak hue sampling and red hue wrap-around."""

from __future__ import annotations

import cv2
import numpy as np

HsvRange = tuple[tuple[int, int, int], tuple[int, int, int]]

# Minimum saturation and value matching Lab 2 to ignore neutral room greys.
_MIN_SAT = 100
_MIN_VAL = 60
_SAMPLE_RADIUS = 2


def sample_cloak_colour(
    frame: np.ndarray,
    center: tuple[int, int] | None = None,
    hue_tol: int = 10,
) -> list[HsvRange]:
    """Sample the Cloak hue at ``center`` and return 1 or 2 HSV ``(low, high)`` ranges.

    Owner: Karim
    Splits into two ranges across OpenCV's ``0`` / ``179`` hue boundary when
    sampling red hues so red Cloaks vanish without clipping.
    """
    if frame.size == 0:
        raise ValueError("frame must be a non-empty BGR image.")

    h, w = frame.shape[:2]
    if center is None:
        cx, cy = w // 2, h // 2
    else:
        cx = max(0, min(int(center[0]), w - 1))
        cy = max(0, min(int(center[1]), h - 1))

    y0, y1 = max(0, cy - _SAMPLE_RADIUS), min(h, cy + _SAMPLE_RADIUS + 1)
    x0, x1 = max(0, cx - _SAMPLE_RADIUS), min(w, cx + _SAMPLE_RADIUS + 1)
    patch_hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hue = int(np.median(patch_hsv[:, :, 0]))

    tol = max(0, int(hue_tol))
    low_h = hue - tol
    high_h = hue + tol

    if low_h < 0 and high_h > 179:
        return [((0, _MIN_SAT, _MIN_VAL), (179, 255, 255))]
    if low_h < 0:
        return [
            ((0, _MIN_SAT, _MIN_VAL), (high_h, 255, 255)),
            ((180 + low_h, _MIN_SAT, _MIN_VAL), (179, 255, 255)),
        ]
    if high_h > 179:
        return [
            ((low_h, _MIN_SAT, _MIN_VAL), (179, 255, 255)),
            ((0, _MIN_SAT, _MIN_VAL), (high_h - 180, 255, 255)),
        ]
    return [((low_h, _MIN_SAT, _MIN_VAL), (high_h, 255, 255))]
