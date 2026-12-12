# Owner: Karim
"""Part 5 — Screen and modes: state, keybinds, warnings, and HUD (inspired by Lab 1 & Lab 2)."""

from __future__ import annotations

import time
import cv2
import numpy as np

from src.any_colour import sample_cloak_colour
from src.cloak_finder import DEFAULT_BLUE_HSV_RANGES
from src.mask_cleaner import create_mask_history

KEY_HINT = "b: BG (2s) | t: Colour | m: Cloak | c: Clone | n: Snap | r: Rec | d: Mask | q: Quit"


def create_initial_state(
    smallest: bool = False,
    countdown_seconds: float = 2.0,
    bg_sample_frames: int = 10,
) -> dict:
    """Create the initial application state for Cloak Mode and Clone Mode."""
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
        "segmenter": None,
        "recording": False,
        "debug_mask": False,
        "mask_history": create_mask_history(),
        "bg_countdown_until": None,
        "bg_countdown_seconds": countdown_seconds,
        "bg_buffer": [],
        "bg_sample_frames": bg_sample_frames,
        "warning": "",
        "warning_until": 0.0,
        "quit": False,
    }


def trigger_background_capture(state: dict, now: float | None = None) -> dict:
    """Start the 2-second countdown before averaging empty-room Background frames."""
    current = time.perf_counter() if now is None else now
    state["bg_countdown_until"] = current + float(state.get("bg_countdown_seconds", 2.0))
    state["bg_buffer"] = []
    return state


def set_warning(state: dict, text: str, now: float | None = None, seconds: float = 4.0) -> None:
    """Show a temporary warning banner on screen and log it."""
    current = time.perf_counter() if now is None else now
    state["warning"] = text
    state["warning_until"] = current + seconds
    print(text)


def apply_sampled_colour(state: dict, frame: np.ndarray, now: float | None = None) -> bool:
    """Sample Cloak colour from frame; reject dark/neutral cloths with a warning."""
    try:
        state["hsv_ranges"] = sample_cloak_colour(frame)
    except ValueError as err:
        set_warning(state, str(err), now=now)
        return False

    state["warning"] = ""
    if "mask_history" in state:
        state["mask_history"].clear()
    return True


def handle_key(
    key: int,
    state: dict,
    now: float | None = None,
    frame: np.ndarray | None = None,
) -> str | None:
    """Handle one cv2.waitKey code and return the action name (or None)."""
    code = key & 0xFF
    if code == 255:
        return None

    char = chr(code).lower()
    if char == "q":
        state["quit"] = True
        return "quit"
    if char == "b":
        trigger_background_capture(state, now=now)
        return "background"
    if char == "t":
        if frame is not None:
            apply_sampled_colour(state, frame, now=now)
        return "colour"
    if char in ("k", "m"):
        state["cloak_mode"] = not state.get("cloak_mode", True)
        return "cloak"
    if char == "c":
        state["clone_mode"] = not state.get("clone_mode", False)
        if not state["clone_mode"]:
            state["clones"] = []
        return "clone"
    if char == "n":
        return "snap"
    if char == "r":
        state["recording"] = not state.get("recording", False)
        return "record"
    if char == "d":
        state["debug_mask"] = not state.get("debug_mask", False)
        return "debug"
    return None


def format_hud_text(state: dict, now: float | None = None) -> str:
    """Format the top status bar string."""
    current = time.perf_counter() if now is None else now
    cloak = "Cloak: ON" if state.get("cloak_mode", True) else "Cloak: OFF"
    if state.get("smallest"):
        cloak += " [Smallest]"

    clone_count = len(state.get("clones", []))
    clone = f"Clone: {'ON' if state.get('clone_mode', False) else 'OFF'} ({clone_count})"

    bg_until = state.get("bg_countdown_until")
    if bg_until is not None:
        left = max(0.0, float(bg_until) - current)
        bg = f"BG: {left:.1f}s"
    elif state.get("background") is not None:
        bg = "BG: Ready"
    else:
        bg = "BG: Press b"

    parts = [cloak, clone, bg, f"FPS: {state.get('fps', 0.0):.1f}"]
    if state.get("recording", False):
        parts.append("REC")
    if state.get("debug_mask", False):
        parts.append("MASK")
    return " | ".join(parts)


def draw_hud(frame: np.ndarray, state: dict, now: float | None = None) -> np.ndarray:
    """Draw status bar, warnings, countdown, colour reticle, and key hints (Karim)."""
    current = time.perf_counter() if now is None else now
    out = frame.copy()
    h, w = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.rectangle(out, (0, 0), (w, 30), (25, 25, 25), -1)
    cv2.putText(out, format_hud_text(state, now=current), (8, 21), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if state.get("recording", False) and w >= 24:
        cv2.circle(out, (w - 14, 15), 6, (0, 0, 255), -1, cv2.LINE_AA)

    warning = state.get("warning", "")
    if warning and current < float(state.get("warning_until", 0.0)):
        cv2.rectangle(out, (0, 30), (w, 56), (0, 0, 160), -1)
        cv2.putText(out, warning, (8, 49), font, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

    bg_until = state.get("bg_countdown_until")
    if bg_until is not None:
        left = float(bg_until) - current
        if left > 0.0:
            msg = f"Step OUT... {left:.1f}s"
            org = (max(8, w // 2 - 120), h // 2)
            cv2.putText(out, msg, org, font, 0.85, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(out, msg, org, font, 0.85, (0, 255, 255), 2, cv2.LINE_AA)

    cv2.circle(out, (w // 2, h // 2), 10, (255, 220, 120), 1, cv2.LINE_AA)
    if h >= 60:
        cv2.rectangle(out, (0, h - 24), (w, h), (25, 25, 25), -1)
        cv2.putText(out, KEY_HINT, (8, h - 7), font, 0.43, (200, 200, 200), 1, cv2.LINE_AA)
    return out
