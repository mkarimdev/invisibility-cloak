# Owner: Karim
"""Part 3 — Mask cleaner: cleanup, temporal smoothing, and blending (inspired by Lab 7 & Lab 8)."""

from __future__ import annotations

from collections import deque
import cv2
import numpy as np

DEFAULT_MASK_HISTORY_LEN = 3


def create_mask_history(maxlen: int = DEFAULT_MASK_HISTORY_LEN) -> deque[np.ndarray]:
    """Create a bounded deque for smoothing recent Cloak masks (Lab 7 style)."""
    return deque(maxlen=maxlen)


def keep_large_blobs(
    mask: np.ndarray,
    ratio: float = 0.25,
    min_fraction: float = 0.002,
) -> np.ndarray:
    """Keep only big white areas so small same-colour room objects do not vanish."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    limit = max(areas.max() * ratio, mask.size * min_fraction)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = areas >= limit
    return (keep[labels] * 255).astype(np.uint8)


def clean_mask(
    raw_mask: np.ndarray,
    history: deque[np.ndarray] | None = None,
    kernel_size: int = 5,
    close_size: int = 15,
    blur_ksize: int = 15,
) -> np.ndarray:
    """Clean a binary Cloak mask into a soft float32 alpha_mask in 0.0..1.0 (Karim)."""
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, open_k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)
    mask = keep_large_blobs(mask)

    current = mask.astype(np.float32) / 255.0
    if history is not None:
        if history and history[-1].shape != current.shape:
            history.clear()
        history.append(current)
        # Keep the full current cloth edge while filling brief frame dropouts.
        smoothed = np.maximum(current, np.mean(history, axis=0)).astype(np.float32)
    else:
        smoothed = current

    if blur_ksize > 1:
        k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
        smoothed = cv2.GaussianBlur(smoothed, (k, k), 0)
    return np.clip(smoothed, 0.0, 1.0).astype(np.float32)


def blend_cloak(
    frame: np.ndarray,
    background: np.ndarray,
    alpha_mask: np.ndarray,
) -> np.ndarray:
    """Alpha-blend Background over frame where alpha_mask > 0 (fast C++ blendLinear)."""
    w1 = np.clip(alpha_mask, 0.0, 1.0).astype(np.float32)
    if w1.ndim == 3:
        w1 = w1[:, :, 0]
    return cv2.blendLinear(background, frame, w1, 1.0 - w1)


def mask_to_bgr(alpha_mask: np.ndarray) -> np.ndarray:
    """Convert a float32 alpha_mask (0.0..1.0) into a uint8 BGR debug image."""
    gray = np.clip(alpha_mask * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
