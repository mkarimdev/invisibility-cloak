# Owner: Karim
"""Part 2 — Cloak finder using HSV colour masking (inspired by Lab 2)."""

from __future__ import annotations

import cv2
import numpy as np

HsvRange = tuple[tuple[int, int, int], tuple[int, int, int]]

# Default blue Cloak range from Lab 2 (H: 100..130, S: 100..255, V: 60..255).
DEFAULT_BLUE_HSV_RANGES: list[HsvRange] = [((100, 100, 60), (130, 255, 255))]


def find_cloak_mask(
    frame: np.ndarray,
    hsv_ranges: list[HsvRange] | None = None,
) -> np.ndarray:
    """Return a 0/255 Cloak mask for pixels matching any (low, high) HSV range (Karim)."""
    ranges = DEFAULT_BLUE_HSV_RANGES if hsv_ranges is None else hsv_ranges
    if not ranges:
        return np.zeros(frame.shape[:2], dtype=np.uint8)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    for low, high in ranges:
        band = cv2.inRange(hsv, np.array(low, np.uint8), np.array(high, np.uint8))
        mask = cv2.bitwise_or(mask, band)
    return mask
