# Owner: Karim
"""Part 7 — Trick recorder: save clips with an 'Edited video' label (inspired by Lab 1)."""

from __future__ import annotations

from pathlib import Path
import time
import cv2
import numpy as np

WATERMARK_TEXT = "Edited video"


def add_edited_watermark(frame: np.ndarray) -> np.ndarray:
    """Burn a subtle 'Edited video' corner label into a copy of frame."""
    if frame.size == 0:
        raise ValueError("frame must not be empty")
    out = frame.copy()
    h, w = out.shape[:2]
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
    (tw, th), _ = cv2.getTextSize(WATERMARK_TEXT, font, scale, thickness)
    org = (max(8, w - tw - 10), max(th + 6, h - 10))
    cv2.putText(out, WATERMARK_TEXT, (org[0] + 1, org[1] + 1), font, scale, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(out, WATERMARK_TEXT, org, font, scale, (220, 220, 220), 1, cv2.LINE_AA)
    return out


class TrickRecorder:
    """Toggleable local video recorder that adds the 'Edited video' disclosure (Karim)."""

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
        """Start or stop recording into output_dir."""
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
        safe_fps = float(min(60.0, max(10.0, fps)))

        for ext, codec in ((".mp4", "mp4v"), (".avi", "MJPG")):
            path = out_root / f"{stem}{ext}"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), safe_fps, (width, height))
            if writer.isOpened():
                self._writer = writer
                self._frame_size = (width, height)
                self.output_path = path
                self.is_recording = True
                return True
            writer.release()

        raise RuntimeError(f"Could not open VideoWriter under {out_root}")

    def write(self, frame: np.ndarray) -> np.ndarray | None:
        """Add 'Edited video' label and write one frame if recording."""
        if not self.is_recording or self._writer is None:
            return None
        marked = add_edited_watermark(frame)
        if self._frame_size is not None and (marked.shape[1], marked.shape[0]) != self._frame_size:
            marked = cv2.resize(marked, self._frame_size)
        self._writer.write(marked)
        return marked

    def release(self) -> None:
        """Close the active VideoWriter safely."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        self.is_recording = False
