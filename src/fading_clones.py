# Owner: Karim
"""Part 8 — Fading clones: render surviving Clones oldest-to-newest with linear decay."""

from __future__ import annotations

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

    out_float = canvas.astype(np.float32)
    for entry in surviving:
        age = max(0.0, float(now) - float(entry["created_at"]))
        decay = float(np.clip(1.0 - (age / fade_seconds), 0.0, 1.0))
        alpha = np.clip(entry["alpha"].astype(np.float32) * decay, 0.0, 1.0)
        alpha_3 = alpha[:, :, None]
        clone_img = entry["image"].astype(np.float32)
        out_float = alpha_3 * clone_img + (1.0 - alpha_3) * out_float

    rendered = np.clip(out_float, 0, 255).astype(np.uint8)
    return rendered, surviving
