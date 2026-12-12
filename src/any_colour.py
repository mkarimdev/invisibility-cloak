# Owner: Karim
"""Part 6 — Any colour: sample Cloak colour with key 't' (inspired by Lab 2)."""

from __future__ import annotations

import cv2
import numpy as np

HsvRange = tuple[tuple[int, int, int], tuple[int, int, int]]

MIN_SAMPLE_SAT = 80
MIN_SAMPLE_VAL = 60
SAMPLE_RADIUS = 5


def check_cloak_colour(sat: int, val: int) -> str:
    """Return an explanation if the sampled colour is too dark or neutral, else ''."""
    if val < MIN_SAMPLE_VAL:
        return "Cloth is too dark - use a bright colour"
    if sat < MIN_SAMPLE_SAT:
        return "Cloth is too grey/white - use a vivid colour"
    return ""


def ranges_from_hsv(hue: int, sat: int, val: int, hue_tol: int = 10) -> list[HsvRange]:
    """Build 1 HSV range (or 2 across 0/179 for red) around a sampled HSV pixel."""
    low_s, high_s = max(50, sat - 60), min(255, sat + 70)
    low_v, high_v = max(40, val - 70), min(255, val + 65)
    tol = max(0, int(hue_tol))
    low_h, high_h = hue - tol, hue + tol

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


def sample_cloak_colour(
    frame: np.ndarray,
    center: tuple[int, int] | None = None,
    hue_tol: int = 10,
) -> list[HsvRange]:
    """Sample Cloak HSV around center and return 1 or 2 (low, high) ranges (Karim)."""
    if frame.size == 0:
        raise ValueError("frame must be a non-empty BGR image.")

    h, w = frame.shape[:2]
    cx, cy = (w // 2, h // 2) if center is None else (
        max(0, min(int(center[0]), w - 1)),
        max(0, min(int(center[1]), h - 1)),
    )
    patch = frame[
        max(0, cy - SAMPLE_RADIUS):min(h, cy + SAMPLE_RADIUS + 1),
        max(0, cx - SAMPLE_RADIUS):min(w, cx + SAMPLE_RADIUS + 1),
    ]
    hsv_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hue, sat, val = (int(np.median(hsv_patch[:, :, i])) for i in range(3))

    problem = check_cloak_colour(sat, val)
    if problem:
        raise ValueError(problem)
    return ranges_from_hsv(hue, sat, val, hue_tol=hue_tol)
