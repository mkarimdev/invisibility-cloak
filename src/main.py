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
from src.screen_modes import (
    create_initial_state,
    draw_hud,
    handle_key,
    trigger_background_capture,
)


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


def process_frame(
    frame: np.ndarray,
    state: dict,
    now: float | None = None,
) -> np.ndarray:
    """Process one BGR frame using the current pipeline state and return HUD output."""
    current_time = time.perf_counter() if now is None else now
    _advance_background_capture(frame, state, current_time)

    output = frame.copy()
    background = state.get("background")
    if state.get("cloak_mode", True) and background is not None:
        raw_mask = find_cloak_mask(frame, state.get("hsv_ranges"))
        cloak_pixels = raw_mask > 0
        output[cloak_pixels] = background[cloak_pixels]

    if state.get("clone_mode", False):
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
        output, state["clones"] = render_clones(
            output,
            clones,
            now=current_time,
            fade_seconds=float(state.get("fade_seconds", 6.0)),
        )
    else:
        state["manual_clone_requested"] = False

    return draw_hud(output, state)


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
            cv2.imshow("Invisibility Cloak", output)

            key = cv2.waitKey(1)
            handle_key(key, state, now=now)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    return run_live(smallest=args.smallest, video_path=args.video)


if __name__ == "__main__":
    raise SystemExit(main())
