# Owner: Karim
"""Part 3 — Mask cleaner (Karim): morphological cleanup, temporal smoothing, and blending."""

from __future__ import annotations

from collections import deque
import cv2
import numpy as np

DEFAULT_MASK_HISTORY_LEN = 3


def create_mask_history(maxlen: int = DEFAULT_MASK_HISTORY_LEN) -> deque[np.ndarray]:
    """Create a bounded deque for temporal averaging of recent Cloak masks."""
    return deque(maxlen=maxlen)


def clean_mask(
    raw_mask: np.ndarray,
    history: deque[np.ndarray] | None = None,
    # 5x5 ellipse clears 1-2 px sensor/HSV specks without eroding thin cloth folds.
    kernel_size: int = 5,
    # 15x15 Gaussian blur (~7 px feather) softens cutout halos along Cloak edges.
    blur_ksize: int = 15,
) -> np.ndarray:
    """Clean a binary Cloak mask (Karim) into a soft float32 alpha_mask in 0.0..1.0.

    Applies morphological opening (removes isolated specks) and closing (fills
    interior holes), optionally averages over recent masks in ``history``, and
    softens edges with Gaussian blur.
    """
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    opened = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

    cleaned_float = (closed.astype(np.float32) / 255.0)
    if history is not None:
        if history and history[-1].shape != cleaned_float.shape:
            history.clear()
        history.append(cleaned_float)
        smoothed = np.mean(history, axis=0).astype(np.float32)
    else:
        smoothed = cleaned_float

    if blur_ksize > 1:
        k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
        smoothed = cv2.GaussianBlur(smoothed, (k, k), 0)

    return np.clip(smoothed, 0.0, 1.0).astype(np.float32)


def blend_cloak(
    frame: np.ndarray,
    background: np.ndarray,
    alpha_mask: np.ndarray,
) -> np.ndarray:
    """Alpha-blend Background over frame where alpha_mask > 0."""
    alpha = np.clip(alpha_mask, 0.0, 1.0).astype(np.float32)
    if alpha.ndim == 2:
        alpha = alpha[:, :, None]

    blended = (
        alpha * background.astype(np.float32)
        + (1.0 - alpha) * frame.astype(np.float32)
    )
    return np.clip(blended, 0, 255).astype(np.uint8)


def mask_to_bgr(alpha_mask: np.ndarray) -> np.ndarray:
    """Convert a float32 alpha_mask (0.0..1.0) into a uint8 BGR debug image."""
    gray = np.clip(alpha_mask * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
