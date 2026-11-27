# Owner: Karim
"""Part 2 — Cloak finder using HSV colour-range thresholding."""

from __future__ import annotations

import cv2
import numpy as np

HsvRange = tuple[tuple[int, int, int], tuple[int, int, int]]

# Default blue Cloak range matching Lab 2 (H: 100..130, S: 100..255, V: 60..255).
DEFAULT_BLUE_HSV_RANGES: list[HsvRange] = [((100, 100, 60), (130, 255, 255))]


def find_cloak_mask(
    frame: np.ndarray,
    hsv_ranges: list[HsvRange] | None = None,
) -> np.ndarray:
    """Detect Cloak pixels matching any (low, high) HSV range.

    Owner: Karim
    Returns a binary uint8 mask (0 or 255) of shape (H, W).
    """
    ranges = DEFAULT_BLUE_HSV_RANGES if hsv_ranges is None else hsv_ranges
    if not ranges:
        return np.zeros(frame.shape[:2], dtype=np.uint8)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    combined = np.zeros(frame.shape[:2], dtype=np.uint8)

    for low, high in ranges:
        low_arr = np.array(low, dtype=np.uint8)
        high_arr = np.array(high, dtype=np.uint8)
        band_mask = cv2.inRange(hsv, low_arr, high_arr)
        combined = cv2.bitwise_or(combined, band_mask)

    return combined
