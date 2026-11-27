"""Behavioral tests for Ticket #5: Clone Mode, Fading Clones & Independent Mode Toggles."""

from __future__ import annotations

import unittest
import numpy as np

from src.clone_maker import capture_clone, maybe_capture_clone
from src.fading_clones import render_clones
from src.main import process_frame
from src.screen_modes import create_initial_state, format_hud_text, handle_key


def _make_bgr_frame(
    height: int = 120,
    width: int = 160,
    color: tuple[int, int, int] = (40, 180, 40),
) -> np.ndarray:
    """Create a solid-colour uint8 BGR frame."""
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:, :] = color
    return frame


class TestCloneMakerModule(unittest.TestCase):
    """Tests for capture_clone and maybe_capture_clone."""

    def test_capture_clone_uses_segmenter_when_provided(self) -> None:
        frame = _make_bgr_frame(64, 64, color=(10, 20, 200))
        calls: list[np.ndarray] = []

        def fake_segmenter(img: np.ndarray) -> np.ndarray:
            calls.append(img)
            prob = np.zeros((64, 64), dtype=np.float32)
            prob[16:48, 16:48] = 0.8
            return prob

        entry = capture_clone(frame, timestamp=12.5, segmenter=fake_segmenter)
        self.assertEqual(len(calls), 1)
        self.assertEqual(entry["image"].dtype, np.uint8)
        self.assertEqual(entry["image"].shape, (64, 64, 3))
        self.assertEqual(entry["alpha"].dtype, np.float32)
        self.assertEqual(entry["alpha"].shape, (64, 64))
        self.assertAlmostEqual(entry["created_at"], 12.5)
        self.assertAlmostEqual(float(entry["alpha"][32, 32]), 0.8, places=5)
        self.assertAlmostEqual(float(entry["alpha"][4, 4]), 0.0, places=5)

        # Mutating source frame must not mutate stored clone image
        frame[0, 0] = (255, 255, 255)
        self.assertEqual(tuple(entry["image"][0, 0]), (10, 20, 200))

    def test_capture_clone_falls_back_to_background_absdiff(self) -> None:
        bg = _make_bgr_frame(64, 64, color=(30, 120, 30))
        frame = bg.copy()
        frame[20:44, 20:44] = (200, 50, 50)  # player silhouette

        entry = capture_clone(frame, timestamp=3.0, background=bg, segmenter=None)
        self.assertEqual(entry["alpha"].dtype, np.float32)
        self.assertGreater(float(entry["alpha"][32, 32]), 0.9)
        self.assertAlmostEqual(float(entry["alpha"][4, 4]), 0.0, places=5)

    def test_maybe_capture_clone_runs_segmentation_only_on_capture_frames(self) -> None:
        frame = _make_bgr_frame(64, 64, color=(50, 50, 200))
        call_count = 0

        def counting_segmenter(img: np.ndarray) -> np.ndarray:
            nonlocal call_count
            call_count += 1
            return np.ones(img.shape[:2], dtype=np.float32)

        clones: list[dict] = []
        # First frame captures immediately
        clones = maybe_capture_clone(
            clones, frame, now=10.0, interval_sec=2.0, segmenter=counting_segmenter
        )
        self.assertEqual(len(clones), 1)
        self.assertEqual(call_count, 1)

        # Intermediate frames before interval_sec do NOT run segmentation
        clones = maybe_capture_clone(
            clones, frame, now=10.5, interval_sec=2.0, segmenter=counting_segmenter
        )
        clones = maybe_capture_clone(
            clones, frame, now=11.9, interval_sec=2.0, segmenter=counting_segmenter
        )
        self.assertEqual(len(clones), 1)
        self.assertEqual(call_count, 1)

        # At interval_sec, segmentation runs and captures a second clone
        clones = maybe_capture_clone(
            clones, frame, now=12.0, interval_sec=2.0, segmenter=counting_segmenter
        )
        self.assertEqual(len(clones), 2)
        self.assertEqual(call_count, 2)


class TestFadingClonesModule(unittest.TestCase):
    """Tests for render_clones draw ordering, linear decay, and pruning."""

    def test_render_clones_draws_oldest_to_newest_with_linear_decay(self) -> None:
        canvas = _make_bgr_frame(64, 64, color=(0, 0, 0))
        alpha = np.zeros((64, 64), dtype=np.float32)
        alpha[16:48, 16:48] = 1.0

        # Older clone (red) created at t=1.0, newer clone (blue) created at t=4.0
        old_clone = {
            "image": _make_bgr_frame(64, 64, color=(0, 0, 200)),
            "alpha": alpha.copy(),
            "created_at": 1.0,
        }
        new_clone = {
            "image": _make_bgr_frame(64, 64, color=(200, 0, 0)),
            "alpha": alpha.copy(),
            "created_at": 4.0,
        }

        # Pass newest first to verify render_clones sorts oldest -> newest
        # At now=4.0 with fade_seconds=6.0:
        #   old_clone decay = 1 - 3/6 = 0.5 -> canvas becomes (0, 0, 100)
        #   new_clone decay = 1 - 0/6 = 1.0 -> overwrites with (200, 0, 0)
        out, surviving = render_clones(
            canvas, [new_clone, old_clone], now=4.0, fade_seconds=6.0
        )
        self.assertEqual(len(surviving), 2)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(tuple(out[32, 32]), (200, 0, 0))
        self.assertEqual(tuple(out[4, 4]), (0, 0, 0))

    def test_render_clones_linear_fade_and_pruning(self) -> None:
        canvas = _make_bgr_frame(64, 64, color=(0, 0, 0))
        alpha = np.ones((64, 64), dtype=np.float32)
        expired = {
            "image": _make_bgr_frame(64, 64, color=(0, 200, 0)),
            "alpha": alpha.copy(),
            "created_at": 0.0,
        }
        half_faded = {
            "image": _make_bgr_frame(64, 64, color=(0, 200, 0)),
            "alpha": alpha.copy(),
            "created_at": 3.0,
        }

        out, surviving = render_clones(
            canvas, [expired, half_faded], now=6.0, fade_seconds=6.0
        )
        # expired (age 6.0 >= 6.0) is pruned; half_faded (age 3.0) has decay 0.5
        self.assertEqual(len(surviving), 1)
        self.assertAlmostEqual(surviving[0]["created_at"], 3.0)
        self.assertEqual(tuple(out[32, 32]), (0, 100, 0))


class TestIndependentModeTogglesAndSeam(unittest.TestCase):
    """Tests for independent Cloak/Clone Mode toggles, manual capture, and HUD."""

    def test_cloak_and_clone_modes_toggle_independently(self) -> None:
        state = create_initial_state()
        self.assertTrue(state["cloak_mode"])
        self.assertFalse(state["clone_mode"])

        # Toggle Clone Mode on via 'c' without changing Cloak Mode
        handle_key(ord("c"), state)
        self.assertTrue(state["cloak_mode"])
        self.assertTrue(state["clone_mode"])

        # Toggle Cloak Mode off via 'k' without changing Clone Mode
        handle_key(ord("k"), state)
        self.assertFalse(state["cloak_mode"])
        self.assertTrue(state["clone_mode"])

        # Toggle Cloak Mode back on via 'm' without changing Clone Mode
        handle_key(ord("m"), state)
        self.assertTrue(state["cloak_mode"])
        self.assertTrue(state["clone_mode"])

        # Toggle Clone Mode off via 'c'
        handle_key(ord("c"), state)
        self.assertTrue(state["cloak_mode"])
        self.assertFalse(state["clone_mode"])

    def test_process_frame_runs_segmenter_only_on_capture_and_supports_manual_n(self) -> None:
        bg = _make_bgr_frame(120, 160, color=(40, 180, 40))
        state = create_initial_state()
        state["background"] = bg
        state["cloak_mode"] = False
        state["clone_mode"] = True
        state["clone_interval"] = 2.0

        calls = 0

        def counting_segmenter(img: np.ndarray) -> np.ndarray:
            nonlocal calls
            calls += 1
            prob = np.zeros(img.shape[:2], dtype=np.float32)
            prob[50:90, 60:100] = 1.0
            return prob

        state["segmenter"] = counting_segmenter

        player_frame = bg.copy()
        player_frame[50:90, 60:100] = (20, 20, 220)

        # t=10.0: captures first clone
        process_frame(player_frame, state, now=10.0)
        self.assertEqual(calls, 1)
        self.assertEqual(len(state["clones"]), 1)

        # t=10.5: no capture
        process_frame(bg.copy(), state, now=10.5)
        self.assertEqual(calls, 1)

        # Manual capture via 'n' at t=11.0 (before 2.0s interval)
        handle_key(ord("n"), state, now=11.0)
        process_frame(player_frame, state, now=11.0)
        self.assertEqual(calls, 2)
        self.assertEqual(len(state["clones"]), 2)

        # HUD reflects both modes and clone count
        hud = format_hud_text(state)
        self.assertIn("Cloak: OFF", hud)
        self.assertIn("Clone: ON (2)", hud)


if __name__ == "__main__":
    unittest.main()
