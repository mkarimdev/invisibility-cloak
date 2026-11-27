"""Behavioral tests for Ticket #6: Trick Recorder & Evaluation Harness."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np

from src.main import process_frame, sync_recorder
from src.screen_modes import create_initial_state, draw_hud, format_hud_text, handle_key
from src.trick_recorder import TrickRecorder, add_edited_watermark
from tests.evaluate import (
    compute_cloak_metrics,
    evaluate_clip,
    evaluate_clips_dir,
    main as evaluate_main,
)


def _make_bgr_frame(
    height: int = 120,
    width: int = 160,
    color: tuple[int, int, int] = (40, 180, 40),
) -> np.ndarray:
    """Create a solid-colour uint8 BGR frame."""
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[:, :] = color
    return frame


class TestTrickRecorder(unittest.TestCase):
    """Tests for add_edited_watermark and TrickRecorder."""

    def test_add_edited_watermark_burns_corner_label_without_mutating_input(self) -> None:
        frame = _make_bgr_frame(120, 200, color=(30, 60, 90))
        original = frame.copy()

        watermarked = add_edited_watermark(frame)

        self.assertEqual(watermarked.shape, frame.shape)
        self.assertEqual(watermarked.dtype, np.uint8)
        self.assertTrue(np.array_equal(frame, original))

        # Watermark must modify pixels in the bottom-right area while leaving top-left untouched
        self.assertFalse(np.array_equal(watermarked[70:115, 70:195], original[70:115, 70:195]))
        self.assertTrue(np.array_equal(watermarked[0:40, 0:60], original[0:40, 0:60]))

    def test_toggle_write_and_release_creates_readable_video_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            recorder = TrickRecorder()
            self.assertFalse(recorder.is_recording)

            started = recorder.toggle(frame_size=(160, 120), fps=15.0, output_dir=tmpdir)
            self.assertTrue(started)
            self.assertTrue(recorder.is_recording)
            self.assertIsNotNone(recorder.output_path)

            frame = _make_bgr_frame(120, 160, color=(20, 150, 20))
            for _ in range(4):
                written = recorder.write(frame)
                self.assertIsNotNone(written)

            stopped = recorder.toggle(frame_size=(160, 120), fps=15.0, output_dir=tmpdir)
            self.assertFalse(stopped)
            self.assertFalse(recorder.is_recording)

            # release() should be idempotent
            recorder.release()

            saved_path = recorder.output_path
            self.assertIsNotNone(saved_path)
            assert saved_path is not None
            self.assertTrue(saved_path.exists())
            self.assertGreater(saved_path.stat().st_size, 0)

            cap = cv2.VideoCapture(str(saved_path))
            self.assertTrue(cap.isOpened())
            ok, read_frame = cap.read()
            cap.release()
            self.assertTrue(ok)
            self.assertEqual(read_frame.shape, (120, 160, 3))


class TestRecordingHudAndMainWiring(unittest.TestCase):
    """Tests for r-key toggle, REC HUD indicator, and main.sync_recorder."""

    def test_r_key_toggles_recording_and_hud_shows_rec(self) -> None:
        state = create_initial_state()
        self.assertFalse(state["recording"])
        self.assertNotIn("REC", format_hud_text(state))

        handle_key(ord("r"), state)
        self.assertTrue(state["recording"])
        self.assertIn("REC", format_hud_text(state))

        frame = _make_bgr_frame(120, 320, color=(50, 50, 50))
        hud_idle = draw_hud(frame, create_initial_state())
        hud_rec = draw_hud(frame, state)
        self.assertFalse(np.array_equal(hud_idle, hud_rec))

        handle_key(ord("r"), state)
        self.assertFalse(state["recording"])
        self.assertNotIn("REC", format_hud_text(state))

    def test_sync_recorder_starts_writes_and_stops_on_state_toggle(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            state = create_initial_state()
            state["background"] = _make_bgr_frame(120, 160, color=(40, 180, 40))
            recorder = TrickRecorder()

            frame = _make_bgr_frame(120, 160, color=(40, 180, 40))
            output = process_frame(frame, state, now=1.0)
            sync_recorder(recorder, output, state, fps=15.0, output_dir=tmpdir)
            self.assertFalse(recorder.is_recording)

            handle_key(ord("r"), state)
            output = process_frame(frame, state, now=1.1)
            sync_recorder(recorder, output, state, fps=15.0, output_dir=tmpdir)
            self.assertTrue(recorder.is_recording)
            output_path = recorder.output_path

            handle_key(ord("r"), state)
            sync_recorder(recorder, output, state, fps=15.0, output_dir=tmpdir)
            self.assertFalse(recorder.is_recording)
            self.assertIsNotNone(output_path)
            assert output_path is not None
            self.assertTrue(output_path.exists())
            self.assertGreater(output_path.stat().st_size, 0)


class TestEvaluationMetricsAndHarness(unittest.TestCase):
    """Tests for compute_cloak_metrics, evaluate_clip, and tests.evaluate CLI."""

    def test_compute_cloak_metrics_exact_values(self) -> None:
        gt = np.zeros((10, 10), dtype=np.uint8)
        gt[0:2, 0:10] = 255  # 20 true cloak pixels, 80 non-cloak pixels

        pred = np.zeros((10, 10), dtype=np.uint8)
        pred[0:1, 0:10] = 255  # 10 TP (vanished) + 10 FN (missed)
        pred[2:3, 0:4] = 255   # 4 FP (false replacement out of 80 non-cloak pixels)

        metrics = compute_cloak_metrics(pred, gt)
        self.assertAlmostEqual(metrics["cloak_vanished_rate"], 0.5, places=6)
        self.assertAlmostEqual(metrics["false_replacement_rate"], 4.0 / 80.0, places=6)

    def test_compute_cloak_metrics_rejects_mismatched_shapes(self) -> None:
        with self.assertRaises(ValueError):
            compute_cloak_metrics(np.zeros((8, 8), dtype=np.uint8), np.zeros((10, 10), dtype=np.uint8))

    def test_evaluate_clip_measures_cloak_rates_and_perf_counter_timing(self) -> None:
        bg = _make_bgr_frame(80, 80, color=(40, 180, 40))
        frame = bg.copy()
        frame[20:60, 20:60] = (200, 30, 30)  # strong blue cloak in BGR

        gt_mask = np.zeros((80, 80), dtype=np.uint8)
        gt_mask[20:60, 20:60] = 255

        result = evaluate_clip(
            frames=[frame, frame, frame],
            gt_masks=[gt_mask, None, gt_mask],
            background=bg,
        )
        self.assertEqual(result["num_frames"], 3)
        self.assertEqual(result["num_evaluated_frames"], 2)
        self.assertGreater(result["cloak_vanished_rate"], 0.85)
        self.assertLess(result["false_replacement_rate"], 0.05)
        self.assertGreater(result["mean_frame_ms"], 0.0)

    def test_evaluate_cli_runs_on_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bg = _make_bgr_frame(64, 64, color=(40, 180, 40))
            frame = bg.copy()
            frame[16:48, 16:48] = (200, 30, 30)
            gt_mask = np.zeros((64, 64), dtype=np.uint8)
            gt_mask[16:48, 16:48] = 255

            bg_path = root / "bg.png"
            frame_path = root / "frame_0.png"
            gt_path = root / "gt_0.png"
            cv2.imwrite(str(bg_path), bg)
            cv2.imwrite(str(frame_path), frame)
            cv2.imwrite(str(gt_path), gt_mask)

            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    [
                        {
                            "name": "clip_01",
                            "background": str(bg_path),
                            "frames": [str(frame_path)],
                            "gt_masks": [str(gt_path)],
                        }
                    ]
                ),
                encoding="utf-8",
            )

            exit_code = evaluate_main(["--manifest", str(manifest_path)])
            self.assertEqual(exit_code, 0)

    def test_evaluate_clips_dir_aligns_sparse_ground_truth_by_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            clip_dir = Path(tmpdir) / "clip_01"
            clip_dir.mkdir()

            bg = _make_bgr_frame(64, 64, color=(40, 180, 40))
            cloak_frame = bg.copy()
            cloak_frame[16:48, 16:48] = (200, 30, 30)  # strong blue cloak in BGR

            gt_mask = np.zeros((64, 64), dtype=np.uint8)
            gt_mask[16:48, 16:48] = 255

            cv2.imwrite(str(clip_dir / "background.png"), bg)
            cv2.imwrite(str(clip_dir / "frame_000.png"), bg)
            cv2.imwrite(str(clip_dir / "frame_001.png"), cloak_frame)
            cv2.imwrite(str(clip_dir / "frame_002.png"), cloak_frame)
            cv2.imwrite(str(clip_dir / "gt_002.png"), gt_mask)

            results = evaluate_clips_dir(Path(tmpdir))
            self.assertEqual(len(results), 1)
            result = results[0]
            self.assertEqual(result["name"], "clip_01")
            self.assertEqual(result["num_frames"], 3)
            self.assertEqual(result["num_evaluated_frames"], 1)
            self.assertGreater(result["cloak_vanished_rate"], 0.70)
            self.assertLess(result["false_replacement_rate"], 0.05)


if __name__ == "__main__":
    unittest.main()
