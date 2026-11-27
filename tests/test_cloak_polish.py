"""Behavioral tests for Ticket #3: Cloak Polish (Mask Cleanup, Temporal Smoothing & Debug View)."""

from __future__ import annotations

from collections import deque
import unittest
import numpy as np

from src.main import process_frame
from src.mask_cleaner import blend_cloak, clean_mask, create_mask_history
from src.screen_modes import create_initial_state, handle_key


def _make_bgr_frame(
    height: int = 120,
    width: int = 160,
    color: tuple[int, int, int] = (40, 180, 40),
) -> np.ndarray:
    """Create a solid-colour uint8 BGR frame."""
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:, :] = color
    return frame


class TestMaskCleanerModule(unittest.TestCase):
    """Tests for morphological cleanup, temporal smoothing, Gaussian blur, and blending."""

    def test_clean_mask_removes_small_specks_and_fills_interior_holes(self) -> None:
        raw_mask = np.zeros((64, 64), dtype=np.uint8)
        # Solid cloak region
        raw_mask[20:44, 20:44] = 255
        # Small 2x2 interior hole inside the cloak
        raw_mask[31:33, 31:33] = 0
        # Small 2x2 isolated noise speck outside the cloak
        raw_mask[4:6, 4:6] = 255

        alpha = clean_mask(raw_mask)

        self.assertEqual(alpha.shape, (64, 64))
        self.assertEqual(alpha.dtype, np.float32)
        self.assertGreaterEqual(float(alpha.min()), 0.0)
        self.assertLessEqual(float(alpha.max()), 1.0)
        # Isolated speck should be removed
        self.assertLess(float(alpha[5, 5]), 0.05)
        # Interior hole should be filled
        self.assertGreater(float(alpha[32, 32]), 0.85)

    def test_clean_mask_softens_edges_with_gaussian_blur(self) -> None:
        raw_mask = np.zeros((64, 64), dtype=np.uint8)
        raw_mask[20:44, 20:44] = 255

        alpha = clean_mask(raw_mask)

        # Softened boundary should contain intermediate alpha values between 0 and 1
        has_soft_edges = bool(np.any((alpha > 0.05) & (alpha < 0.95)))
        self.assertTrue(has_soft_edges)

    def test_clean_mask_temporal_smoothing_with_deque_maxlen_3(self) -> None:
        history = create_mask_history()
        self.assertIsInstance(history, deque)
        self.assertEqual(history.maxlen, 3)

        cloak_mask = np.zeros((64, 64), dtype=np.uint8)
        cloak_mask[16:48, 16:48] = 255
        empty_mask = np.zeros((64, 64), dtype=np.uint8)

        # Two frames with cloak, then one sudden empty frame (flicker)
        clean_mask(cloak_mask, history=history)
        clean_mask(cloak_mask, history=history)
        alpha_after_drop = clean_mask(empty_mask, history=history)

        # Temporal average of [1, 1, 0] keeps center ~0.67 instead of snapping to 0
        center_val = float(alpha_after_drop[32, 32])
        self.assertGreater(center_val, 0.5)
        self.assertLess(center_val, 0.85)

        # Two more empty frames flush the deque(maxlen=3)
        clean_mask(empty_mask, history=history)
        alpha_settled = clean_mask(empty_mask, history=history)
        self.assertAlmostEqual(float(alpha_settled[32, 32]), 0.0, places=5)

    def test_blend_cloak_interpolates_frame_and_background(self) -> None:
        frame = _make_bgr_frame(height=30, width=30, color=(10, 20, 30))
        background = _make_bgr_frame(height=30, width=30, color=(110, 120, 130))
        alpha_mask = np.zeros((30, 30), dtype=np.float32)
        alpha_mask[:, 10:20] = 0.5
        alpha_mask[:, 20:30] = 1.0

        blended = blend_cloak(frame, background, alpha_mask)

        self.assertEqual(blended.shape, frame.shape)
        self.assertEqual(blended.dtype, np.uint8)
        self.assertEqual(tuple(blended[15, 5]), (10, 20, 30))
        self.assertEqual(tuple(blended[15, 15]), (60, 70, 80))
        self.assertEqual(tuple(blended[15, 25]), (110, 120, 130))


class TestCloakPolishPipelineSeam(unittest.TestCase):
    """High-level tests for smooth blending and debug mask view through process_frame."""

    def test_full_mode_smoothly_blends_cloak_without_smallest_flag(self) -> None:
        bg = _make_bgr_frame(height=120, width=160, color=(40, 180, 40))
        state = create_initial_state(smallest=False)
        state["background"] = bg

        frame = bg.copy()
        frame[50:95, 70:125] = (220, 40, 20)  # strong blue cloak

        out = process_frame(frame, state, now=1.0)

        self.assertEqual(out.shape, frame.shape)
        self.assertEqual(out.dtype, np.uint8)
        # Interior of cloak matches background
        np.testing.assert_array_equal(out[72, 97], bg[72, 97])
        # Edge pixel should be smoothly blended (neither pure cloak nor pure background)
        edge_pixel = out[50, 97]
        self.assertFalse(np.array_equal(edge_pixel, frame[50, 97]))
        self.assertFalse(np.array_equal(edge_pixel, bg[50, 97]))

    def test_d_key_toggles_live_debug_mask_view(self) -> None:
        bg = _make_bgr_frame(height=120, width=160, color=(40, 180, 40))
        state = create_initial_state(smallest=False)
        state["background"] = bg

        frame = bg.copy()
        frame[50:90, 70:120] = (220, 40, 20)  # blue cloak

        self.assertFalse(state["debug_mask"])
        handle_key(ord("d"), state)
        self.assertTrue(state["debug_mask"])

        debug_out = process_frame(frame, state, now=2.0)
        self.assertEqual(debug_out.shape, frame.shape)
        self.assertEqual(debug_out.dtype, np.uint8)
        # Cloak interior in debug mask view is bright white grayscale
        self.assertEqual(tuple(debug_out[70, 95]), (255, 255, 255))
        # Background area (outside HUD) is black in debug mask view
        self.assertEqual(tuple(debug_out[70, 20]), (0, 0, 0))

        # Toggle debug mask off again
        handle_key(ord("d"), state)
        self.assertFalse(state["debug_mask"])

        normal_out = process_frame(frame, state, now=2.1)
        np.testing.assert_array_equal(normal_out[70, 95], bg[70, 95])


if __name__ == "__main__":
    unittest.main()
