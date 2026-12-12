# Owner: Karim
"""Part 8 — Fading clones: draw Clones oldest-to-newest and fade over time (inspired by Lab 8)."""

from __future__ import annotations

import cv2
import numpy as np


def render_clones(
    canvas: np.ndarray,
    clones: list[dict],
    now: float,
    fade_seconds: float = 6.0,
) -> tuple[np.ndarray, list[dict]]:
    """Draw surviving Clones oldest-to-newest with linear alpha decay (Karim)."""
    if fade_seconds <= 0.0 or not clones:
        return canvas.copy(), []

    surviving = [
        entry for entry in clones
        if (float(now) - float(entry["created_at"])) < fade_seconds
        and entry["image"].shape == canvas.shape
    ]
    surviving.sort(key=lambda entry: float(entry["created_at"]))

    rendered = canvas.copy()
    for entry in surviving:
        age = max(0.0, float(now) - float(entry["created_at"]))
        decay = max(0.0, min(1.0, 1.0 - age / fade_seconds))
        w1 = np.clip(entry["alpha"].astype(np.float32) * decay, 0.0, 1.0)
        rendered = cv2.blendLinear(entry["image"], rendered, w1, 1.0 - w1)

    return rendered, surviving
