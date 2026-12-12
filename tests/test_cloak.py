"""Unit tests for the Invisibility Cloak pipeline, Lab 8 segmentation, and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np

import segment_tools
from src.any_colour import sample_cloak_colour
from src.background import average_background, capture_background, update_background
from src.cloak_finder import DEFAULT_BLUE_HSV_RANGES, find_cloak_mask
from src.clone_maker import MAX_CLONES, capture_clone, maybe_capture_clone
from src.fading_clones import render_clones
from src.main import process_frame, render_effect, resize_to_width
from src.mask_cleaner import blend_cloak, clean_mask, create_mask_history, keep_large_blobs
from src.screen_modes import apply_sampled_colour, create_initial_state, draw_hud, handle_key
from src.trick_recorder import TrickRecorder, add_edited_watermark
from tests.evaluate import (
    compute_cloak_metrics,
    evaluate_clip,
    evaluate_folder,
    polygon_to_mask,
    save_ground_truth,
)


def _make_room(h: int = 120, w: int = 160) -> np.ndarray:
    room = np.empty((h, w, 3), dtype=np.uint8)
    room[:] = (60, 140, 60)
    return room


class TestCloakPipeline(unittest.TestCase):
    def test_part1_background_capture_average_and_update(self) -> None:
        room = _make_room()
        copied = capture_background(room)
        self.assertTrue(np.array_equal(copied, room))
        copied[0, 0] = (0, 0, 0)
        self.assertFalse(np.array_equal(copied, room))

        f1 = np.full((32, 32, 3), 100, dtype=np.uint8)
        f2 = np.full((32, 32, 3), 120, dtype=np.uint8)
        avg = average_background([f1, f2])
        self.assertEqual(int(avg[0, 0, 0]), 110)

        exclude = np.zeros((32, 32), dtype=np.uint8)
        exclude[10:20, 10:20] = 255
        updated = update_background(f1, f2, exclude_mask=exclude, alpha=0.5)
        self.assertEqual(int(updated[0, 0, 0]), 110)
        self.assertEqual(int(updated[15, 15, 0]), 100)

    def test_part2_cloak_finder_blue_and_custom_range(self) -> None:
        frame = _make_room()
        frame[30:90, 40:120] = (230, 30, 20)
        mask = find_cloak_mask(frame, DEFAULT_BLUE_HSV_RANGES)
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(int(mask[60, 80]), 255)
        self.assertEqual(int(mask[5, 5]), 0)
        self.assertEqual(int(find_cloak_mask(frame, []).sum()), 0)

    def test_part3_mask_cleaner_drops_small_blobs_and_blends(self) -> None:
        raw = np.zeros((120, 160), dtype=np.uint8)
        raw[30:90, 50:120] = 255      # large cloak (4200 px)
        raw[55:58, 80:83] = 0          # small interior hole
        raw[5:8, 5:8] = 255            # tiny speck
        raw[10:25, 10:25] = 255        # small blue cup (225 px < 25% of 4200)

        kept = keep_large_blobs(raw)
        self.assertEqual(int(kept[15, 15]), 0)
        self.assertEqual(int(kept[60, 85]), 255)

        history = create_mask_history()
        alpha = clean_mask(raw, history=history)
        self.assertEqual(alpha.dtype, np.float32)
        self.assertGreater(float(alpha[56, 81]), 0.8)
        self.assertLess(float(alpha[6, 6]), 0.1)
        self.assertLess(float(alpha[15, 15]), 0.1)

        room = _make_room()
        cloth = room.copy()
        cloth[30:90, 50:120] = (230, 30, 20)
        blended = blend_cloak(cloth, room, alpha)
        self.assertLess(np.abs(blended[60, 85].astype(int) - room[60, 85].astype(int)).mean(), 5)

    def test_part6_any_colour_samples_green_red_and_rejects_neutral(self) -> None:
        green = np.full((60, 60, 3), (0, 200, 0), dtype=np.uint8)
        ranges = sample_cloak_colour(green)
        self.assertEqual(len(ranges), 1)
        self.assertEqual(int(find_cloak_mask(green, ranges).min()), 255)

        red = np.full((60, 60, 3), (0, 0, 220), dtype=np.uint8)
        red_ranges = sample_cloak_colour(red)
        self.assertEqual(len(red_ranges), 2)
        self.assertEqual(int(find_cloak_mask(red, red_ranges).min()), 255)

        for bgr in ((10, 10, 10), (130, 130, 130), (245, 245, 245)):
            with self.assertRaises(ValueError):
                sample_cloak_colour(np.full((60, 60, 3), bgr, dtype=np.uint8))

    def test_lab8_segment_tools_person_prob(self) -> None:
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        prob = segment_tools.person_prob(img)
        self.assertEqual(prob.shape, (120, 160))
        self.assertEqual(prob.dtype, np.float32)
        self.assertGreaterEqual(float(prob.min()), 0.0)
        self.assertLessEqual(float(prob.max()), 1.0)

    def test_part4_and_part8_clones_and_fading(self) -> None:
        room = _make_room()
        person_frame = room.copy()
        person_frame[20:100, 40:100] = (40, 40, 220)

        entry = capture_clone(person_frame, timestamp=1.0, background=room, segmenter=lambda f: 1 / 0)
        self.assertGreater(float(entry["alpha"][60, 70]), 0.5)

        clones: list[dict] = []
        clones = maybe_capture_clone(clones, room, now=0.0, background=room, segmenter=lambda f: np.zeros(f.shape[:2], np.float32))
        self.assertEqual(len(clones), 0)  # empty room skipped

        fake_seg = lambda f: (f[:, :, 2] > 150).astype(np.float32)
        clones = maybe_capture_clone(clones, person_frame, now=0.0, interval_sec=2.0, segmenter=fake_seg)
        clones = maybe_capture_clone(clones, person_frame, now=1.0, interval_sec=2.0, segmenter=fake_seg)
        self.assertEqual(len(clones), 1)
        clones = maybe_capture_clone(clones, person_frame, now=2.5, interval_sec=2.0, segmenter=fake_seg)
        self.assertEqual(len(clones), 2)

        for i in range(MAX_CLONES + 4):
            clones = maybe_capture_clone(clones, person_frame, now=10.0 + i * 3.0, interval_sec=2.0, segmenter=fake_seg)
        self.assertEqual(len(clones), MAX_CLONES)

        rendered, alive = render_clones(room, clones[-2:], now=clones[-1]["created_at"] + 0.5, fade_seconds=6.0)
        self.assertEqual(len(alive), 2)
        self.assertFalse(np.array_equal(rendered, room))
        _, alive_after = render_clones(room, clones[-2:], now=clones[-1]["created_at"] + 20.0, fade_seconds=6.0)
        self.assertEqual(len(alive_after), 0)

    def test_part5_screen_modes_keys_warning_and_hud(self) -> None:
        state = create_initial_state()
        dark = np.full((60, 60, 3), (10, 10, 10), dtype=np.uint8)
        old_ranges = list(state["hsv_ranges"])
        self.assertFalse(apply_sampled_colour(state, dark, now=1.0))
        self.assertEqual(state["hsv_ranges"], old_ranges)
        self.assertTrue(bool(state["warning"]))

        self.assertEqual(handle_key(ord("c"), state), "clone")
        self.assertTrue(state["clone_mode"])
        state["clones"] = [{"image": dark, "alpha": np.ones((60, 60), np.float32), "created_at": 0.0}]
        handle_key(ord("c"), state)
        self.assertFalse(state["clone_mode"])
        self.assertEqual(state["clones"], [])

        hud = draw_hud(_make_room(), state, now=2.0)
        self.assertEqual(hud.shape, (120, 160, 3))

    def test_part7_trick_recorder_watermark_and_video(self) -> None:
        room = _make_room()
        self.assertFalse(np.array_equal(add_edited_watermark(room), room))
        with tempfile.TemporaryDirectory() as tmp:
            rec = TrickRecorder()
            self.assertTrue(rec.toggle((160, 120), fps=20.0, output_dir=tmp))
            for _ in range(4):
                rec.write(room)
            self.assertFalse(rec.toggle((160, 120), fps=20.0, output_dir=tmp))
            self.assertIsNotNone(rec.output_path)
            self.assertTrue(rec.output_path.exists() and rec.output_path.stat().st_size > 0)

    def test_main_process_frame_and_resize(self) -> None:
        wide = _make_room(120, 1280)
        resized = resize_to_width(wide, 640)
        self.assertEqual(resized.shape, (60, 640, 3))

        room = _make_room()
        cloth = room.copy()
        cloth[30:90, 40:120] = (230, 30, 20)

        state = create_initial_state()
        handle_key(ord("b"), state, now=0.0)
        for i in range(12):
            process_frame(room, state, now=2.1 + i * 0.05)
        self.assertIsNotNone(state["background"])

        out = render_effect(cloth, state, now=4.0)
        self.assertLess(np.abs(out[40:80, 50:110].astype(int) - room[40:80, 50:110].astype(int)).mean(), 5)

    def test_part9_evaluation_pipeline(self) -> None:
        room = _make_room()
        green_cloth = room.copy()
        green_cloth[30:90, 40:120] = (0, 200, 0)
        truth = polygon_to_mask([(40, 30), (119, 30), (119, 89), (40, 89)], (120, 160))

        metrics = compute_cloak_metrics(np.zeros((120, 160), np.float32), np.zeros((120, 160), np.uint8))
        self.assertEqual(metrics["cloak_vanished_rate"], 1.0)
        self.assertEqual(metrics["false_replacement_rate"], 0.0)

        ranges = sample_cloak_colour(green_cloth, center=(80, 60))
        res = evaluate_clip([room, green_cloth], [None, truth], background=room, hsv_ranges=ranges)
        self.assertGreater(res["cloak_vanished_rate"], 0.95)
        self.assertLess(res["false_replacement_rate"], 0.05)

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            clip_a = folder / "clip_a.mp4"
            writer = cv2.VideoWriter(str(clip_a), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (160, 120))
            for i in range(25):
                writer.write(room if i < 16 else green_cloth)
            writer.release()
            save_ground_truth(clip_a, 22, truth)
            (folder / "clip_b.mp4").write_bytes(clip_a.read_bytes())

            rows = evaluate_folder(folder)
            self.assertEqual(len(rows), 2)
            self.assertTrue(any("error" in r for r in rows))
            self.assertGreater(rows[0]["cloak_vanished_rate"], 0.9)
            self.assertTrue((folder / "evaluation_results.csv").exists())


if __name__ == "__main__":
    unittest.main()
