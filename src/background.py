# Owner: Karim
"""Part 1 — Background capture and averaging (inspired by Lab 1 & Lab 7)."""

from __future__ import annotations

from collections.abc import Sequence
import numpy as np


def capture_background(frame: np.ndarray) -> np.ndarray:
    """Capture a uint8 BGR Background copy from one empty-room frame (Karim)."""
    return frame.astype(np.uint8, copy=True)


def average_background(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Average empty-room frames into a clean Background (Lab 7 style)."""
    if not frames:
        raise ValueError("frames must contain at least one BGR frame.")
    mean_frame = np.mean([f.astype(np.float32) for f in frames], axis=0)
    return np.clip(np.rint(mean_frame), 0, 255).astype(np.uint8)


def update_background(
    background: np.ndarray,
    frame: np.ndarray,
    exclude_mask: np.ndarray | None = None,
    alpha: float = 0.05,
) -> np.ndarray:
    """Slowly blend frame into Background while freezing pixels in exclude_mask."""
    if alpha <= 0.0:
        return background.astype(np.uint8, copy=True)
    blended = (1.0 - alpha) * background.astype(np.float32) + alpha * frame.astype(np.float32)
    updated = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    if exclude_mask is not None:
        frozen = exclude_mask > 0
        updated[frozen] = background[frozen]
    return updated
