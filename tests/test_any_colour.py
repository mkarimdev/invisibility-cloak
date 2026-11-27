"""Behavioral tests for Ticket #4: Any Colour (t-key sampling & red hue wrap-around)."""

from __future__ import annotations

import unittest
import cv2
import numpy as np

from src.any_colour import sample_cloak_colour
from src.cloak_finder import find_cloak_mask
from src.main import process_frame
from src.screen_modes import create_initial_state, draw_hud, handle_key


def _make_hsv_bgr_frame(
    height: int,
    width: int,
    hsv_color: tuple[int, int, int],
) -> np.ndarray:
    """Create a solid uint8 BGR frame from an OpenCV HSV tuple (H:0..179, S, V)."""
    hsv = np.empty((height, width, 3), dtype=np.uint8)
    hsv[:, :] = hsv_color
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


class TestSampleCloakColour(unittest.TestCase):
    """Tests for pure HSV colour sampling and red hue wrap-around splitting."""

    def test_standard_green_colour_returns_single_hsv_range(self) -> None:
        frame = _make_hsv_bgr_frame(64, 64, (60, 200, 200))
        ranges = sample_cloak_colour(frame, hue_tol=10)

        self.assertEqual(len(ranges), 1)
        low, high = ranges[0]
        self.assertGreaterEqual(low[0], 0)
        self.assertLessEqual(high[0], 179)
        self.assertLessEqual(low[0], 60)
        self.assertGreaterEqual(high[0], 60)

        mask = find_cloak_mask(frame, ranges)
        self.assertTrue(np.all(mask == 255))

    def test_red_hue_near_zero_splits_into_two_wraparound_ranges(self) -> None:
        frame_low_red = _make_hsv_bgr_frame(64, 64, (3, 220, 220))
        ranges = sample_cloak_colour(frame_low_red, hue_tol=10)

        self.assertEqual(len(ranges), 2)
        self.assertEqual(ranges[0][0][0], 0)
        self.assertEqual(ranges[1][1][0], 179)

        # Both H=3 and wrapped H=177 red pixels should be detected without clipping
        frame_high_red = _make_hsv_bgr_frame(64, 64, (177, 220, 220))
        self.assertTrue(np.all(find_cloak_mask(frame_low_red, ranges) == 255))
        self.assertTrue(np.all(find_cloak_mask(frame_high_red, ranges) == 255))

    def test_red_hue_near_179_splits_into_two_wraparound_ranges(self) -> None:
        frame_high_red = _make_hsv_bgr_frame(64, 64, (177, 220, 220))
        ranges = sample_cloak_colour(frame_high_red, hue_tol=10)

        self.assertEqual(len(ranges), 2)
        lows = [r[0][0] for r in ranges]
        highs = [r[1][0] for r in ranges]
        self.assertIn(0, lows)
        self.assertIn(179, highs)

        frame_low_red = _make_hsv_bgr_frame(64, 64, (2, 220, 220))
        self.assertTrue(np.all(find_cloak_mask(frame_high_red, ranges) == 255))
        self.assertTrue(np.all(find_cloak_mask(frame_low_red, ranges) == 255))

    def test_custom_center_samples_requested_coordinates(self) -> None:
        frame = _make_hsv_bgr_frame(64, 80, (60, 200, 200))  # green left
        right_yellow = _make_hsv_bgr_frame(64, 40, (28, 220, 220))
        frame[:, 40:] = right_yellow

        ranges = sample_cloak_colour(frame, center=(60, 32), hue_tol=8)
        self.assertEqual(len(ranges), 1)
        low, high = ranges[0]
        self.assertTrue(low[0] <= 28 <= high[0])

    def test_empty_frame_raises_value_error(self) -> None:
        empty = np.empty((0, 0, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            sample_cloak_colour(empty)


class TestLiveTKeyAndReticleSeam(unittest.TestCase):
    """Tests for center sampling reticle and live t-key calibration."""

    def test_hud_draws_subtle_center_reticle(self) -> None:
        frame = _make_hsv_bgr_frame(120, 160, (60, 180, 150))
        state = create_initial_state()
        out = draw_hud(frame, state)

        cx, cy = 80, 60
        patch_before = frame[cy - 12 : cy + 13, cx - 12 : cx + 13]
        patch_after = out[cy - 12 : cy + 13, cx - 12 : cx + 13]
        self.assertFalse(np.array_equal(patch_before, patch_after))
        # Center pixel itself stays unobstructed
        np.testing.assert_array_equal(out[cy, cx], frame[cy, cx])

    def test_t_key_updates_hsv_ranges_and_makes_red_cloak_vanish(self) -> None:
        bg = _make_hsv_bgr_frame(120, 160, (60, 180, 160))  # green room
        state = create_initial_state()
        state["background"] = bg

        # Calibration frame with red cloth in the center sampling reticle
        cal_frame = bg.copy()
        cal_frame[45:75, 65:95] = _make_hsv_bgr_frame(30, 30, (2, 220, 220))

        handle_key(ord("t"), state, now=1.0)
        process_frame(cal_frame, state, now=1.0)

        self.assertEqual(len(state["hsv_ranges"]), 2)

        # Now test a red cloak (at H=178, wrapped side) away from HUD and reticle
        test_frame = bg.copy()
        test_frame[50:90, 110:150] = _make_hsv_bgr_frame(40, 40, (178, 220, 220))

        # Run through the 3-frame temporal smoothing window at the new cloak position
        for step in range(3):
            out = process_frame(test_frame, state, now=2.0 + step * 0.03)
        np.testing.assert_array_equal(out[70, 130], bg[70, 130])

    def test_t_key_with_frame_updates_immediately(self) -> None:
        state = create_initial_state()
        red_frame = _make_hsv_bgr_frame(64, 64, (178, 220, 220))

        handle_key(ord("t"), state, now=1.0, frame=red_frame)
        self.assertEqual(len(state["hsv_ranges"]), 2)

    def test_dark_brown_sampling_matches_brown_without_matching_brighter_skin(self) -> None:
        brown_bgr = _make_hsv_bgr_frame(60, 60, (14, 85, 90))
        skin_bgr = _make_hsv_bgr_frame(60, 60, (14, 115, 190))

        ranges = sample_cloak_colour(brown_bgr)
        brown_hit = float(np.mean(find_cloak_mask(brown_bgr, ranges) > 0))
        skin_hit = float(np.mean(find_cloak_mask(skin_bgr, ranges) > 0))

        self.assertGreaterEqual(brown_hit, 0.90)
        self.assertLessEqual(skin_hit, 0.10)


if __name__ == "__main__":
    unittest.main()
