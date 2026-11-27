# Owner: Karim
"""Part 4 — Clone maker: capture player Clone snapshots on capture frames."""

from __future__ import annotations

import importlib
from typing import Callable

import cv2
import numpy as np

Segmenter = Callable[[np.ndarray], np.ndarray]


def _resolve_segmenter(segmenter: Segmenter | None) -> Segmenter | None:
    """Return explicit segmenter, or segment_tools.person_prob if installed."""
    if segmenter is not None:
        return segmenter
    try:
        mod = importlib.import_module("segment_tools")
        return getattr(mod, "person_prob", None)
    except ImportError:
        return None


def _background_diff_alpha(
    frame: np.ndarray,
    background: np.ndarray | None,
    # 25/255 luma threshold rejects webcam sensor noise and minor exposure drift.
    diff_threshold: int = 25,
) -> np.ndarray:
    """Compute a soft foreground silhouette alpha mask via cv2.absdiff fallback."""
    h, w = frame.shape[:2]
    if background is None or background.shape != frame.shape:
        return np.ones((h, w), dtype=np.float32)

    diff = cv2.absdiff(frame, background)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, diff_threshold, 255, cv2.THRESH_BINARY)
    # 5x5 blur softens jagged binary threshold edges around the Clone silhouette.
    soft = cv2.GaussianBlur(binary.astype(np.float32) / 255.0, (5, 5), 0)
    return np.clip(soft, 0.0, 1.0).astype(np.float32)


def capture_clone(
    frame: np.ndarray,
    timestamp: float,
    background: np.ndarray | None = None,
    segmenter: Segmenter | None = None,
) -> dict:
    """Capture a single CloneEntry snapshot, running segmentation on this frame only.

    Owner: Karim
    """
    active_segmenter = _resolve_segmenter(segmenter)
    if active_segmenter is not None:
        raw_alpha = np.asarray(active_segmenter(frame), dtype=np.float32)
        if raw_alpha.ndim == 3:
            raw_alpha = raw_alpha[:, :, 0]
        alpha = np.clip(raw_alpha, 0.0, 1.0).astype(np.float32)
    else:
        alpha = _background_diff_alpha(frame, background)

    return {
        "image": frame.copy(),
        "alpha": alpha,
        "created_at": float(timestamp),
    }


def maybe_capture_clone(
    clones: list[dict],
    frame: np.ndarray,
    now: float,
    interval_sec: float = 2.0,
    background: np.ndarray | None = None,
    segmenter: Segmenter | None = None,
) -> list[dict]:
    """Capture a new Clone only when interval_sec has elapsed since the latest Clone."""
    if clones:
        last_created = max(float(entry["created_at"]) for entry in clones)
        if (now - last_created) < interval_sec:
            return list(clones)

    new_clone = capture_clone(
        frame,
        timestamp=now,
        background=background,
        segmenter=segmenter,
    )
    return [*clones, new_clone]
