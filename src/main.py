# Owner: Karim
"""Live-loop integrator and pure frame-processing seam for Invisibility Cloak."""

from __future__ import annotations

import argparse
import time
import cv2
import numpy as np

from src.background import average_background
from src.cloak_finder import find_cloak_mask
from src.clone_maker import capture_clone, maybe_capture_clone
from src.fading_clones import render_clones
from src.mask_cleaner import (
    blend_cloak,
    clean_mask,
    create_mask_history,
    mask_to_bgr,
)
from src.screen_modes import (
    apply_sampled_colour,
    create_initial_state,
    draw_hud,
    handle_key,
    trigger_background_capture,
)
from src.trick_recorder import TrickRecorder


def _advance_background_capture(
    frame: np.ndarray, state: dict, now: float
) -> None:
    """Collect empty-room frames once the 2-second countdown finishes."""
    countdown_until = state.get("bg_countdown_until")
    if countdown_until is None or now < countdown_until:
        return

    bg_buffer: list[np.ndarray] = state.setdefault("bg_buffer", [])
    bg_buffer.append(frame.copy())
    target_frames = int(state.get("bg_sample_frames", 10))

    if len(bg_buffer) >= target_frames:
        state["background"] = average_background(bg_buffer)
        state["bg_buffer"] = []
        state["bg_countdown_until"] = None


def _apply_cloak_effect(
    frame: np.ndarray,
    state: dict,
    background: np.ndarray | None,
) -> np.ndarray:
    """Apply Cloak Mode replacement (or debug mask view) and return the updated frame."""
    if not state.get("cloak_mode", True):
        if state.get("debug_mask", False) and not state.get("smallest", False):
            return np.zeros_like(frame)
        return frame.copy()

    raw_mask = find_cloak_mask(frame, state.get("hsv_ranges"))
    if state.get("smallest", False):
        output = frame.copy()
        if background is not None:
            cloak_pixels = raw_mask > 0
            output[cloak_pixels] = background[cloak_pixels]
        return output

    history = state.setdefault("mask_history", create_mask_history())
    alpha_mask = clean_mask(raw_mask, history=history)
    if state.get("debug_mask", False):
        return mask_to_bgr(alpha_mask)
    if background is not None:
        return blend_cloak(frame, background, alpha_mask)
    return frame.copy()


def _apply_clone_effect(
    frame: np.ndarray,
    output: np.ndarray,
    state: dict,
    background: np.ndarray | None,
    current_time: float,
) -> np.ndarray:
    """Capture and render fading Clones when Clone Mode is enabled."""
    if not state.get("clone_mode", False):
        state["manual_clone_requested"] = False
        return output

    clones = state.get("clones", [])
    segmenter = state.get("segmenter")
    if state.pop("manual_clone_requested", False):
        clones = [
            *clones,
            capture_clone(
                frame,
                timestamp=current_time,
                background=background,
                segmenter=segmenter,
            ),
        ]
    else:
        clones = maybe_capture_clone(
            clones,
            frame,
            now=current_time,
            interval_sec=float(state.get("clone_interval", 2.0)),
            background=background,
            segmenter=segmenter,
        )

    rendered, state["clones"] = render_clones(
        output,
        clones,
        now=current_time,
        fade_seconds=float(state.get("fade_seconds", 6.0)),
    )
    return rendered


def process_frame(
    frame: np.ndarray,
    state: dict,
    now: float | None = None,
) -> np.ndarray:
    """Process one BGR frame using the current pipeline state and return HUD output.

    Owner: Karim
    """
    current_time = time.perf_counter() if now is None else now
    _advance_background_capture(frame, state, current_time)

    if state.pop("sample_colour_requested", False):
        apply_sampled_colour(state, frame)

    background = state.get("background")
    output = _apply_cloak_effect(frame, state, background)
    output = _apply_clone_effect(frame, output, state, background, current_time)
    return draw_hud(output, state)


def sync_recorder(
    recorder: TrickRecorder,
    output: np.ndarray,
    state: dict,
    fps: float = 30.0,
    output_dir: str = "recordings",
) -> None:
    """Start, write to, or stop TrickRecorder based on state['recording']."""
    wants_recording = bool(state.get("recording", False))
    frame_size = (output.shape[1], output.shape[0])
    if wants_recording and not recorder.is_recording:
        recorder.toggle(frame_size=frame_size, fps=fps, output_dir=output_dir)
    elif not wants_recording and recorder.is_recording:
        recorder.toggle(frame_size=frame_size, fps=fps, output_dir=output_dir)
        return

    if recorder.is_recording:
        recorder.write(output)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for live webcam or offline video playback."""
    parser = argparse.ArgumentParser(description="Invisibility Cloak live pipeline")
    parser.add_argument(
        "--smallest",
        action="store_true",
        help="Run Deliverable #2 Smallest Working Version (still camera + default Cloak)",
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Path to an offline video file instead of webcam",
    )
    return parser.parse_args(argv)


def run_live(smallest: bool = False, video_path: str | None = None) -> int:
    """Run the live webcam or video-file loop with FPS tracking and HUD."""
    source: int | str = video_path if video_path is not None else 0
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Could not open video source: {source}")
        return 1

    state = create_initial_state(smallest=smallest)
    trigger_background_capture(state, now=time.perf_counter())
    recorder = TrickRecorder()

    prev_time = time.perf_counter()
    try:
        while not state.get("quit", False):
            ok, frame = cap.read()
            if not ok:
                break

            if video_path is None:
                frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            dt = max(now - prev_time, 1e-6)
            state["fps"] = 1.0 / dt
            prev_time = now

            output = process_frame(frame, state, now=now)
            sync_recorder(recorder, output, state, fps=state["fps"])
            cv2.imshow("Invisibility Cloak", output)

            key = cv2.waitKey(1)
            handle_key(key, state, now=now, frame=frame)
    finally:
        recorder.release()
        cap.release()
        cv2.destroyAllWindows()

    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    return run_live(smallest=args.smallest, video_path=args.video)


if __name__ == "__main__":
    raise SystemExit(main())
