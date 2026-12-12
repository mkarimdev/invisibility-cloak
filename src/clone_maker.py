# Owner: Karim
"""Part 4 — Clone maker: cut out player Clones on capture frames (inspired by Lab 8)."""

from __future__ import annotations

import importlib
from typing import Callable
import cv2
import numpy as np

Segmenter = Callable[[np.ndarray], np.ndarray]
MAX_CLONES = 12
MIN_PERSON_MEAN = 0.003


def _resolve_segmenter(segmenter: Segmenter | None) -> Segmenter | None:
    if segmenter is not None:
        return segmenter
    try:
        return getattr(importlib.import_module("segment_tools"), "person_prob", None)
    except Exception:
        return None


def _background_diff_alpha(
    frame: np.ndarray,
    background: np.ndarray | None,
    diff_threshold: int = 30,
) -> np.ndarray:
    """Fallback person mask from Background difference when person_prob is unavailable."""
    if background is None or background.shape != frame.shape:
        return np.zeros(frame.shape[:2], dtype=np.float32)

    gray_diff = cv2.cvtColor(cv2.absdiff(frame, background), cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray_diff, diff_threshold, 255, cv2.THRESH_BINARY)
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (9, 9), 0)
    return np.clip(soft, 0.0, 1.0).astype(np.float32)


def has_person(alpha: np.ndarray) -> bool:
    """Return True when the cut-out mask actually contains a person."""
    return float(alpha.mean()) >= MIN_PERSON_MEAN


def capture_clone(
    frame: np.ndarray,
    timestamp: float,
    background: np.ndarray | None = None,
    segmenter: Segmenter | None = None,
) -> dict:
    """Capture one CloneEntry snapshot, running person_prob only on this frame (Karim)."""
    active = _resolve_segmenter(segmenter)
    alpha: np.ndarray | None = None
    if active is not None:
        try:
            prob = np.asarray(active(frame), dtype=np.float32)
            if prob.ndim == 3:
                prob = prob[:, :, 0]
            if prob.size > 0 and float(prob.max()) > 1.5:
                prob = prob / 255.0
            if prob.shape != frame.shape[:2]:
                prob = cv2.resize(prob, (frame.shape[1], frame.shape[0]))
            alpha = np.clip(prob, 0.0, 1.0).astype(np.float32)
        except Exception as err:
            print(f"person_prob failed ({err}); falling back to background diff.")

    if alpha is None:
        alpha = _background_diff_alpha(frame, background)

    return {"image": frame.copy(), "alpha": alpha, "created_at": float(timestamp)}


def maybe_capture_clone(
    clones: list[dict],
    frame: np.ndarray,
    now: float,
    interval_sec: float = 2.0,
    background: np.ndarray | None = None,
    segmenter: Segmenter | None = None,
) -> list[dict]:
    """Capture a new Clone when interval_sec has passed and a person is visible."""
    if clones:
        last_created = max(float(entry["created_at"]) for entry in clones)
        if (now - last_created) < interval_sec:
            return list(clones)

    entry = capture_clone(frame, timestamp=now, background=background, segmenter=segmenter)
    if not has_person(entry["alpha"]):
        return list(clones)
    return [*clones, entry][-MAX_CLONES:]
