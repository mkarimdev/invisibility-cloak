# Owner: Karim
"""Part 7 — Trick recorder: local video capture with 'Edited video' watermark."""

from __future__ import annotations

from pathlib import Path
import time
import cv2
import numpy as np


WATERMARK_TEXT = "Edited video"


def add_edited_watermark(frame: np.ndarray) -> np.ndarray:
    """Burn a subtle 'Edited video' corner label into a copy of the BGR frame."""
    if frame.size == 0:
        raise ValueError("frame must not be empty")

    output = frame.copy()
    h, w = output.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1
    (text_w, text_h), _ = cv2.getTextSize(WATERMARK_TEXT, font, scale, thickness)

    x = max(8, w - text_w - 10)
    # Sit just above the 24px bottom HUD hint bar when the frame is tall enough.
    y = max(text_h + 6, h - 30) if h >= 60 else max(text_h + 4, h - 8)

    # Subtle shadow + soft light-gray label for legibility on any background
    cv2.putText(
        output,
        WATERMARK_TEXT,
        (x + 1, y + 1),
        font,
        scale,
        (20, 20, 20),
        thickness + 1,
        cv2.LINE_AA,
    )
    cv2.putText(
        output,
        WATERMARK_TEXT,
        (x, y),
        font,
        scale,
        (215, 215, 215),
        thickness,
        cv2.LINE_AA,
    )
    return output


class TrickRecorder:
    """Toggleable local video recorder that burns an 'Edited video' disclosure.

    Owner: Karim
    """

    def __init__(self) -> None:
        self._writer: cv2.VideoWriter | None = None
        self._frame_size: tuple[int, int] | None = None
        self._clip_counter: int = 0
        self.is_recording: bool = False
        self.output_path: Path | None = None

    def toggle(
        self,
        frame_size: tuple[int, int],
        fps: float = 30.0,
        output_dir: str | Path = "recordings",
    ) -> bool:
        """Start or stop recording to a timestamped file under output_dir."""
        if self.is_recording:
            self.release()
            return False

        width, height = int(frame_size[0]), int(frame_size[1])
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid frame_size: {frame_size}")

        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        self._clip_counter += 1
        stem = f"trick_{time.strftime('%Y%m%d_%H%M%S')}_{self._clip_counter:02d}"
        safe_fps = max(float(fps), 1.0)

        candidates = (
            (out_root / f"{stem}.mp4", "mp4v"),
            (out_root / f"{stem}.avi", "MJPG"),
        )
        writer: cv2.VideoWriter | None = None
        chosen_path: Path | None = None
        for path, codec in candidates:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            candidate = cv2.VideoWriter(str(path), fourcc, safe_fps, (width, height))
            if candidate.isOpened():
                writer = candidate
                chosen_path = path
                break
            candidate.release()

        if writer is None or chosen_path is None:
            raise RuntimeError(f"Could not open VideoWriter under {out_root}")

        self._writer = writer
        self._frame_size = (width, height)
        self.output_path = chosen_path
        self.is_recording = True
        return True

    def write(self, frame: np.ndarray) -> np.ndarray | None:
        """Burn the 'Edited video' watermark and write one frame if recording."""
        if not self.is_recording or self._writer is None:
            return None

        watermarked = add_edited_watermark(frame)
        if self._frame_size is not None:
            target_w, target_h = self._frame_size
            if watermarked.shape[1] != target_w or watermarked.shape[0] != target_h:
                watermarked = cv2.resize(watermarked, (target_w, target_h))

        self._writer.write(watermarked)
        return watermarked

    def release(self) -> None:
        """Close the active VideoWriter cleanly (safe to call multiple times)."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        self.is_recording = False
