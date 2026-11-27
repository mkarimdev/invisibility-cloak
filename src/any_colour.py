# Owner: Karim
"""Part 6 — Any colour: live Cloak hue sampling and red hue wrap-around."""

from __future__ import annotations

import cv2
import numpy as np

HsvRange = tuple[tuple[int, int, int], tuple[int, int, int]]

# Minimum S/V floor avoids matching pure neutral blacks/greys while adaptive
# tolerances keep darker/muted cloths matched without grabbing brighter skin.
_MIN_FLOOR = 30
_SAT_TOL_LOW = 60
_SAT_TOL_HIGH = 70
_VAL_TOL = 65
# 11x11 patch matches the 10 px radius sampling reticle to average out cloth folds.
_SAMPLE_RADIUS = 5


def sample_cloak_colour(
    frame: np.ndarray,
    center: tuple[int, int] | None = None,
    hue_tol: int = 10,
) -> list[HsvRange]:
    """Sample the Cloak HSV at ``center`` and return 1 or 2 ``(low, high)`` ranges.

    Owner: Karim
    Centers saturation and brightness around the sampled cloth while splitting
    across OpenCV's ``0`` / ``179`` hue boundary when sampling red hues.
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
    sat = int(np.median(patch_hsv[:, :, 1]))
    val = int(np.median(patch_hsv[:, :, 2]))

    low_s = max(_MIN_FLOOR, sat - _SAT_TOL_LOW)
    high_s = min(255, sat + _SAT_TOL_HIGH)
    low_v = max(_MIN_FLOOR, val - _VAL_TOL)
    high_v = min(255, val + _VAL_TOL)

    tol = max(0, int(hue_tol))
    low_h = hue - tol
    high_h = hue + tol

    if low_h < 0 and high_h > 179:
        return [((0, low_s, low_v), (179, high_s, high_v))]
    if low_h < 0:
        return [
            ((0, low_s, low_v), (high_h, high_s, high_v)),
            ((180 + low_h, low_s, low_v), (179, high_s, high_v)),
        ]
    if high_h > 179:
        return [
            ((low_h, low_s, low_v), (179, high_s, high_v)),
            ((0, low_s, low_v), (high_h - 180, high_s, high_v)),
        ]
    return [((low_h, low_s, low_v), (high_h, high_s, high_v))]
