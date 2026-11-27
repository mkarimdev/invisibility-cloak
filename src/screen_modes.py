# Owner: Karim
"""Part 5 — Screen and modes: state management, key handling, and HUD rendering."""

from __future__ import annotations

import time
import cv2
import numpy as np

from src.any_colour import sample_cloak_colour
from src.cloak_finder import DEFAULT_BLUE_HSV_RANGES
from src.mask_cleaner import create_mask_history


def create_initial_state(
    smallest: bool = False,
    countdown_seconds: float = 2.0,
    bg_sample_frames: int = 10,
) -> dict:
    """Create the initial application state for Cloak Mode and Background capture."""
    return {
        "cloak_mode": True,
        "clone_mode": False,
        "smallest": smallest,
        "background": None,
        "hsv_ranges": list(DEFAULT_BLUE_HSV_RANGES),
        "fps": 0.0,
        "clones": [],
        "clone_interval": 2.0,
        "fade_seconds": 6.0,
        "manual_clone_requested": False,
        "segmenter": None,
        "recording": False,
        "debug_mask": False,
        "mask_history": create_mask_history(),
        "bg_countdown_until": None,
        "bg_countdown_seconds": countdown_seconds,
        "bg_buffer": [],
        "bg_sample_frames": bg_sample_frames,
        "sample_colour_requested": False,
        "quit": False,
    }


def trigger_background_capture(state: dict, now: float | None = None) -> dict:
    """Start the 2-second countdown before averaging empty-room Background frames."""
    current_time = time.perf_counter() if now is None else now
    state["bg_countdown_until"] = current_time + float(
        state.get("bg_countdown_seconds", 2.0)
    )
    state["bg_buffer"] = []
    return state


def apply_sampled_colour(state: dict, frame: np.ndarray) -> dict:
    """Sample Cloak colour from frame, update hsv_ranges, and reset mask_history."""
    state["hsv_ranges"] = sample_cloak_colour(frame)
    state["sample_colour_requested"] = False
    if "mask_history" in state:
        state["mask_history"].clear()
    return state


def handle_key(
    key: int,
    state: dict,
    now: float | None = None,
    frame: np.ndarray | None = None,
) -> dict:
    """Update state in response to a cv2.waitKey code."""
    code = key & 0xFF
    if code == 255:
        return state

    char = chr(code).lower()
    if char == "q":
        state["quit"] = True
    elif char == "b":
        trigger_background_capture(state, now=now)
    elif char == "t":
        if frame is not None:
            apply_sampled_colour(state, frame)
        else:
            state["sample_colour_requested"] = True
    elif char == "d":
        state["debug_mask"] = not state.get("debug_mask", False)
    elif char in ("k", "m"):
        state["cloak_mode"] = not state.get("cloak_mode", True)
    elif char == "c":
        state["clone_mode"] = not state.get("clone_mode", False)
    elif char == "n":
        state["manual_clone_requested"] = True
    elif char == "r":
        state["recording"] = not state.get("recording", False)

    return state


def format_hud_text(state: dict) -> str:
    """Format the top HUD status string with Cloak Mode, Clone Mode, Clone count, BG, and FPS."""
    cloak_label = "Cloak: ON" if state.get("cloak_mode", True) else "Cloak: OFF"
    if state.get("smallest"):
        cloak_label += " [Smallest]"

    clone_count = len(state.get("clones", []))
    clone_state = "ON" if state.get("clone_mode", False) else "OFF"
    clone_label = f"Clone: {clone_state} ({clone_count})"

    fps_text = f"FPS: {state.get('fps', 0.0):.1f}"
    bg_until = state.get("bg_countdown_until")
    if bg_until is not None:
        bg_status = "BG: Capturing..."
    elif state.get("background") is not None:
        bg_status = "BG: Ready"
    else:
        bg_status = "BG: None"

    hud_text = f"{cloak_label} | {clone_label} | {bg_status} | {fps_text}"
    if state.get("recording", False):
        hud_text += " | REC"
    if state.get("debug_mask", False):
        hud_text += " | Debug: MASK"
    return hud_text


def draw_hud(frame: np.ndarray, state: dict) -> np.ndarray:
    """Draw the top mode/FPS status bar and bottom keybind hint bar.

    Owner: Karim
    """
    output = frame.copy()
    h, w = output.shape[:2]

    # Top status bar
    cv2.rectangle(output, (0, 0), (w, 32), (25, 25, 25), -1)
    hud_text = format_hud_text(state)
    cv2.putText(
        output,
        hud_text,
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    if state.get("recording", False) and w >= 24:
        cv2.circle(output, (w - 14, 16), 6, (0, 0, 255), -1, cv2.LINE_AA)

    # Subtle center sampling reticle for t-key Cloak colour calibration
    cv2.circle(output, (w // 2, h // 2), 10, (255, 220, 120), 1, cv2.LINE_AA)

    # Bottom keybind hint bar
    if h >= 60:
        cv2.rectangle(output, (0, h - 24), (w, h), (25, 25, 25), -1)
        cv2.putText(
            output,
            "b: BG (2s) | t: Sample | m: Cloak | c: Clone | n: Snap | r: Rec | d: Debug | q: Quit",
            (8, h - 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

    return output
