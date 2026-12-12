# Owner: Karim
"""Live-loop integrator for Invisibility Cloak (inspired by Lab 1 & Lab 4)."""

from __future__ import annotations

import argparse
import time
import cv2
import numpy as np

from src.background import average_background
from src.cloak_finder import find_cloak_mask
from src.clone_maker import MAX_CLONES, capture_clone, has_person, maybe_capture_clone
from src.fading_clones import render_clones
from src.mask_cleaner import blend_cloak, clean_mask, create_mask_history, mask_to_bgr
from src.screen_modes import create_initial_state, draw_hud, handle_key, trigger_background_capture
from src.trick_recorder import TrickRecorder

FRAME_WIDTH = 640


def resize_to_width(frame: np.ndarray, width: int = FRAME_WIDTH) -> np.ndarray:
    """Shrink wide frames to `width` so live FPS stays high."""
    if width <= 0 or frame.shape[1] <= width:
        return frame
    scale = width / frame.shape[1]
    return cv2.resize(frame, (width, int(round(frame.shape[0] * scale))), interpolation=cv2.INTER_AREA)


def _advance_background_capture(frame: np.ndarray, state: dict, now: float) -> None:
    until = state.get("bg_countdown_until")
    if until is None or now < until:
        return
    buf: list[np.ndarray] = state.setdefault("bg_buffer", [])
    buf.append(frame.copy())
    if len(buf) >= int(state.get("bg_sample_frames", 10)):
        state["background"] = average_background(buf)
        state["bg_buffer"] = []
        state["bg_countdown_until"] = None


def _apply_cloak(frame: np.ndarray, state: dict, background: np.ndarray | None) -> np.ndarray:
    if not state.get("cloak_mode", True):
        if state.get("debug_mask", False) and not state.get("smallest", False):
            return np.zeros_like(frame)
        return frame.copy()

    raw = find_cloak_mask(frame, state.get("hsv_ranges"))
    if state.get("smallest", False):
        out = frame.copy()
        if background is not None:
            hit = raw > 0
            out[hit] = background[hit]
        return out

    history = state.setdefault("mask_history", create_mask_history())
    alpha = clean_mask(raw, history=history)
    if state.get("debug_mask", False):
        return mask_to_bgr(alpha)
    if background is not None:
        return blend_cloak(frame, background, alpha)
    return frame.copy()


def _apply_clones(
    frame: np.ndarray,
    canvas: np.ndarray,
    state: dict,
    background: np.ndarray | None,
    now: float,
    manual_snap: bool = False,
) -> np.ndarray:
    if not state.get("clone_mode", False):
        return canvas

    clones = state.get("clones", [])
    segmenter = state.get("segmenter")
    if manual_snap:
        entry = capture_clone(frame, timestamp=now, background=background, segmenter=segmenter)
        if has_person(entry["alpha"]):
            clones = [*clones, entry][-MAX_CLONES:]
    else:
        clones = maybe_capture_clone(
            clones,
            frame,
            now=now,
            interval_sec=float(state.get("clone_interval", 2.0)),
            background=background,
            segmenter=segmenter,
        )

    rendered, state["clones"] = render_clones(
        canvas, clones, now=now, fade_seconds=float(state.get("fade_seconds", 6.0))
    )
    return rendered


def render_effect(
    frame: np.ndarray,
    state: dict,
    now: float | None = None,
    manual_snap: bool = False,
) -> np.ndarray:
    """Run one frame through Background capture, Cloak Mode, and Clone Mode (no HUD)."""
    current = time.perf_counter() if now is None else now
    _advance_background_capture(frame, state, current)
    background = state.get("background")
    out = _apply_cloak(frame, state, background)
    return _apply_clones(frame, out, state, background, current, manual_snap=manual_snap)


def process_frame(frame: np.ndarray, state: dict, now: float | None = None) -> np.ndarray:
    """Process one BGR frame and draw the HUD overlay (Karim)."""
    current = time.perf_counter() if now is None else now
    effect = render_effect(frame, state, now=current)
    return draw_hud(effect, state, now=current)


def sync_recorder(
    recorder: TrickRecorder,
    frame: np.ndarray,
    state: dict,
    fps: float = 30.0,
    output_dir: str = "recordings",
) -> None:
    """Start, write to, or stop TrickRecorder based on state['recording']."""
    wants = bool(state.get("recording", False))
    size = (frame.shape[1], frame.shape[0])
    if wants and not recorder.is_recording:
        recorder.toggle(frame_size=size, fps=fps, output_dir=output_dir)
    elif not wants and recorder.is_recording:
        recorder.toggle(frame_size=size, fps=fps, output_dir=output_dir)
        return

    if recorder.is_recording:
        recorder.write(frame)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for live camera or video playback."""
    parser = argparse.ArgumentParser(description="Invisibility Cloak")
    parser.add_argument("--smallest", action="store_true", help="Smallest Working Version (Deliverable #2)")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    parser.add_argument("--video", type=str, default=None, help="Video file instead of camera")
    parser.add_argument("--width", type=int, default=FRAME_WIDTH, help="Max frame width (default 640)")
    parser.add_argument("--no-flip", action="store_true", help="Do not mirror the camera frame")
    return parser.parse_args(argv)


def run_live(
    smallest: bool = False,
    camera: int = 0,
    video_path: str | None = None,
    width: int = FRAME_WIDTH,
    flip: bool = True,
) -> int:
    """Open camera or video file and run the live Invisibility Cloak loop."""
    source: int | str = video_path if video_path is not None else camera
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Could not open video source: {source}. Check connection, permissions, or try --camera 1.")
        return 1

    state = create_initial_state(smallest=smallest)
    trigger_background_capture(state, now=time.perf_counter())
    recorder = TrickRecorder()
    manual_snap = False
    prev = time.perf_counter()

    try:
        while not state.get("quit", False):
            ok, frame = cap.read()
            if not ok:
                break
            frame = resize_to_width(frame, width)
            if video_path is None and flip:
                frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            fps = 1.0 / max(now - prev, 1e-6)
            state["fps"] = fps if state["fps"] == 0.0 else 0.9 * state["fps"] + 0.1 * fps
            prev = now

            effect = render_effect(frame, state, now=now, manual_snap=manual_snap)
            manual_snap = False
            sync_recorder(recorder, effect, state, fps=state["fps"])
            cv2.imshow("Invisibility Cloak", draw_hud(effect, state, now=now))

            action = handle_key(cv2.waitKey(1), state, now=now, frame=frame)
            if action == "snap":
                manual_snap = True
    finally:
        recorder.release()
        cap.release()
        cv2.destroyAllWindows()
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    return run_live(
        smallest=args.smallest,
        camera=args.camera,
        video_path=args.video,
        width=args.width,
        flip=not args.no_flip,
    )


if __name__ == "__main__":
    raise SystemExit(main())
