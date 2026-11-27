# Owner: Karim
"""Part 1 — Background capture, multi-frame averaging, and selective update."""

from __future__ import annotations

from collections.abc import Sequence
import numpy as np


def capture_background(frame: np.ndarray) -> np.ndarray:
    """Capture a clean uint8 BGR Background copy from a single empty-room frame.

    Owner: Karim
    """
    return frame.astype(np.uint8, copy=True)


def average_background(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Average multiple empty-room BGR frames into one low-noise Background."""
    if not frames:
        raise ValueError("frames must contain at least one BGR frame.")
    stacked = np.mean([f.astype(np.float32) for f in frames], axis=0)
    return np.clip(np.rint(stacked), 0, 255).astype(np.uint8)


def update_background(
    background: np.ndarray,
    frame: np.ndarray,
    exclude_mask: np.ndarray | None = None,
    alpha: float = 0.05,
) -> np.ndarray:
    """Update Background outside excluded Cloak/player regions.

    Pixels where ``exclude_mask > 0`` stay frozen so a still player does not
    fade into the Background.
    """
    if alpha <= 0.0:
        return background.astype(np.uint8, copy=True)

    blended = (
        (1.0 - alpha) * background.astype(np.float32)
        + alpha * frame.astype(np.float32)
    )
    updated = np.clip(np.rint(blended), 0, 255).astype(np.uint8)

    if exclude_mask is not None:
        frozen = exclude_mask > 0
        updated[frozen] = background[frozen]

    return updated
