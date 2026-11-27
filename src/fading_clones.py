# Owner: Karim
"""Part 8 — Fading clones: render surviving Clones oldest-to-newest with linear decay."""

from __future__ import annotations

import cv2
import numpy as np


def render_clones(
    canvas: np.ndarray,
    clones: list[dict],
    now: float,
    fade_seconds: float = 6.0,
) -> tuple[np.ndarray, list[dict]]:
    """Draw surviving Clones oldest-to-newest with linear alpha decay and prune expired.

    Owner: Karim
    """
    if fade_seconds <= 0.0 or not clones:
        return canvas.copy(), []

    surviving: list[dict] = []
    for entry in clones:
        age = max(0.0, float(now) - float(entry["created_at"]))
        if age < fade_seconds:
            surviving.append(entry)

    # Sort oldest -> newest so newer Clones draw on top of older Clones.
    surviving.sort(key=lambda entry: float(entry["created_at"]))

    rendered = canvas.copy()
    for entry in surviving:
        age = max(0.0, float(now) - float(entry["created_at"]))
        decay = float(np.clip(1.0 - (age / fade_seconds), 0.0, 1.0))
        if decay <= 0.0:
            continue

        raw_alpha = entry["alpha"]
        ys, xs = np.nonzero(raw_alpha > 0.004)
        if ys.size == 0:
            continue

        # Blend only the clone's non-zero bounding box in OpenCV C++ to keep 640x480 fast.
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        w1 = np.clip(raw_alpha[y0:y1, x0:x1].astype(np.float32) * decay, 0.0, 1.0)
        w2 = 1.0 - w1
        rendered[y0:y1, x0:x1] = cv2.blendLinear(
            entry["image"][y0:y1, x0:x1],
            rendered[y0:y1, x0:x1],
            w1,
            w2,
        )

    return rendered, surviving
