"""Behavioral tests for Deliverable #2: Smallest Working Version."""

from __future__ import annotations

import unittest
import numpy as np

from src.background import average_background, capture_background, update_background
from src.cloak_finder import DEFAULT_BLUE_HSV_RANGES, find_cloak_mask
from src.main import process_frame
from src.screen_modes import (
    create_initial_state,
    handle_key,
    trigger_background_capture,
)


def _make_bgr_frame(
    height: int = 64,
    width: int = 64,
    color: tuple[int, int, int] = (40, 180, 40),
) -> np.ndarray:
    """Create a solid-colour uint8 BGR frame."""
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:, :] = color
    return frame


class TestBackgroundModule(unittest.TestCase):
    """Tests for pure background capture, averaging, and selective update."""

    def test_capture_background_returns_uint8_copy(self) -> None:
        frame = _make_bgr_frame(color=(20, 120, 30))
        bg = capture_background(frame)
        self.assertEqual(bg.shape, frame.shape)
        self.assertEqual(bg.dtype, np.uint8)
        np.testing.assert_array_equal(bg, frame)
        bg[0, 0] = (0, 0, 0)
        self.assertEqual(tuple(frame[0, 0]), (20, 120, 30))

    def test_average_background_reduces_noise_across_frames(self) -> None:
        f1 = _make_bgr_frame(color=(100, 100, 100))
        f2 = _make_bgr_frame(color=(120, 140, 160))
        avg = average_background([f1, f2])
        self.assertEqual(avg.dtype, np.uint8)
        self.assertEqual(tuple(avg[0, 0]), (110, 120, 130))

    def test_average_background_rejects_empty_sequence(self) -> None:
        with self.assertRaises(ValueError):
            average_background([])

    def test_update_background_keeps_excluded_mask_frozen(self) -> None:
        bg = _make_bgr_frame(color=(50, 50, 50))
        frame = _make_bgr_frame(color=(150, 150, 150))
        exclude = np.zeros((64, 64), dtype=np.uint8)
        exclude[:32, :32] = 255

        updated = update_background(bg, frame, exclude_mask=exclude, alpha=0.5)
        self.assertEqual(updated.dtype, np.uint8)
        # Excluded region remains frozen at original background
        self.assertEqual(tuple(updated[10, 10]), (50, 50, 50))
        # Unmasked region moves toward new frame
        self.assertEqual(tuple(updated[40, 40]), (100, 100, 100))


class TestCloakFinderModule(unittest.TestCase):
    """Tests for HSV cloak mask detection."""

    def test_find_cloak_mask_detects_default_blue_region(self) -> None:
        frame = _make_bgr_frame(color=(30, 160, 30))  # green room background
        frame[16:48, 16:48] = (220, 40, 20)  # strong blue cloak in BGR

        mask = find_cloak_mask(frame, DEFAULT_BLUE_HSV_RANGES)
        self.assertEqual(mask.shape, (64, 64))
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(mask[32, 32], 255)
        self.assertEqual(mask[4, 4], 0)

    def test_find_cloak_mask_supports_multiple_hsv_ranges(self) -> None:
        frame = _make_bgr_frame(color=(30, 160, 30))  # green background
        frame[8:24, 8:24] = (220, 40, 20)  # blue
        frame[40:56, 40:56] = (20, 30, 220)  # red

        ranges = [
            ((100, 100, 60), (130, 255, 255)),  # blue
            ((0, 100, 60), (10, 255, 255)),     # red low hue
        ]
        mask = find_cloak_mask(frame, ranges)
        self.assertEqual(mask[16, 16], 255)
        self.assertEqual(mask[48, 48], 255)
        self.assertEqual(mask[32, 32], 0)


class TestProcessFrameSeam(unittest.TestCase):
    """High-level tests through process_frame(frame, state)."""

    def test_cloak_pixels_replaced_by_stored_background(self) -> None:
        bg = _make_bgr_frame(height=120, width=160, color=(40, 180, 40))
        state = create_initial_state(smallest=True)
        state["background"] = bg

        frame = bg.copy()
        # Place a blue cloak in the bottom-right away from the top HUD bar
        frame[60:100, 80:130] = (220, 40, 20)

        out = process_frame(frame, state, now=10.0)
        self.assertEqual(out.shape, frame.shape)
        self.assertEqual(out.dtype, np.uint8)
        # Cloak region should now match the green background
        np.testing.assert_array_equal(out[80, 105], bg[80, 105])

    def test_b_key_triggers_two_second_countdown_and_averages_background(self) -> None:
        state = create_initial_state(smallest=True, countdown_seconds=2.0, bg_sample_frames=3)
        handle_key(ord("b"), state, now=100.0)
        self.assertIsNotNone(state["bg_countdown_until"])
        self.assertAlmostEqual(state["bg_countdown_until"], 102.0)

        # During countdown (< 2.0s), background is not captured yet
        f_during = _make_bgr_frame(height=120, width=160, color=(10, 10, 10))
        process_frame(f_during, state, now=101.0)
        self.assertIsNone(state["background"])

        # After 2.0s, collect 3 frames and average them into background
        f1 = _make_bgr_frame(height=120, width=160, color=(30, 90, 60))
        f2 = _make_bgr_frame(height=120, width=160, color=(50, 110, 80))
        f3 = _make_bgr_frame(height=120, width=160, color=(40, 100, 70))
        process_frame(f1, state, now=102.0)
        self.assertIsNone(state["background"])
        process_frame(f2, state, now=102.1)
        self.assertIsNone(state["background"])
        process_frame(f3, state, now=102.2)

        self.assertIsNotNone(state["background"])
        self.assertIsNone(state["bg_countdown_until"])
        self.assertEqual(tuple(state["background"][80, 80]), (40, 100, 70))

    def test_hud_draws_mode_and_fps(self) -> None:
        bg = _make_bgr_frame(height=120, width=160, color=(40, 180, 40))
        state = create_initial_state(smallest=True)
        state["background"] = bg
        state["fps"] = 29.5

        out = process_frame(bg.copy(), state, now=5.0)
        # Top HUD bar should modify top pixels compared to raw solid background
        self.assertFalse(np.array_equal(out[:20, :80], bg[:20, :80]))


if __name__ == "__main__":
    unittest.main()
