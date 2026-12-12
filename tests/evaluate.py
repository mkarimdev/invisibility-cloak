# Owner: Karim
"""Part 9 — Test lead: hand-label ground truth and evaluate 20 test clips."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time
from typing import Sequence
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.any_colour import check_cloak_colour, ranges_from_hsv
from src.background import average_background
from src.cloak_finder import DEFAULT_BLUE_HSV_RANGES, find_cloak_mask
from src.main import FRAME_WIDTH, resize_to_width
from src.mask_cleaner import blend_cloak, clean_mask, create_mask_history

EVAL_BG_FRAMES = 15
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


def compute_cloak_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, float]:
    """Compute Cloak Vanished Rate and False Replacement Rate against ground truth."""
    pred = (pred_mask >= 0.5) if pred_mask.dtype.kind == "f" else (pred_mask > 0)
    cloak = gt_mask > 0
    cloak_px = int(np.count_nonzero(cloak))
    other_px = int(np.count_nonzero(~cloak))
    return {
        "cloak_vanished_rate": float(np.count_nonzero(pred & cloak) / cloak_px) if cloak_px else 1.0,
        "false_replacement_rate": float(np.count_nonzero(pred & ~cloak) / other_px) if other_px else 0.0,
    }


def polygon_to_mask(points: list[tuple[int, int]], shape: tuple[int, int]) -> np.ndarray:
    """Rasterize polygon corners into a binary 0/255 mask."""
    mask = np.zeros(shape[:2], dtype=np.uint8)
    if len(points) >= 3:
        cv2.fillPoly(mask, [np.array(points, dtype=np.int32)], 255)
    return mask


def save_ground_truth(video_path: Path, frame_index: int, mask: np.ndarray) -> tuple[Path, Path]:
    """Save <stem>_mask.png and <stem>_gt.json alongside the video clip."""
    mask_path = video_path.with_name(f"{video_path.stem}_mask.png")
    json_path = video_path.with_name(f"{video_path.stem}_gt.json")
    cv2.imwrite(str(mask_path), mask)
    json_path.write_text(json.dumps({"frame": int(frame_index)}), encoding="utf-8")
    return mask_path, json_path


def evaluate_clip(
    frames: Sequence[np.ndarray],
    gt_masks: Sequence[np.ndarray | None],
    background: np.ndarray,
    hsv_ranges: list[tuple[tuple[int, int, int], tuple[int, int, int]]] | None = None,
    smallest: bool = False,
) -> dict[str, float | int]:
    """Run the Cloak pipeline on frames and report accuracy and perf_counter FPS."""
    if not frames or len(frames) != len(gt_masks):
        raise ValueError("frames and gt_masks must be non-empty and the same length")

    ranges = list(DEFAULT_BLUE_HSV_RANGES) if hsv_ranges is None else hsv_ranges
    history = create_mask_history()
    times_ms: list[float] = []
    vanished: list[float] = []
    false_repl: list[float] = []

    for frame, gt in zip(frames, gt_masks):
        t0 = time.perf_counter()
        raw = find_cloak_mask(frame, ranges)
        if smallest:
            pred: np.ndarray = raw
            out = frame.copy()
            hit = raw > 0
            out[hit] = background[hit]
        else:
            alpha = clean_mask(raw, history=history)
            pred = alpha
            _ = blend_cloak(frame, background, alpha)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

        if gt is not None:
            metrics = compute_cloak_metrics(pred, gt)
            vanished.append(metrics["cloak_vanished_rate"])
            false_repl.append(metrics["false_replacement_rate"])

    mean_ms = float(np.mean(times_ms))
    return {
        "cloak_vanished_rate": float(np.mean(vanished)) if vanished else 0.0,
        "false_replacement_rate": float(np.mean(false_repl)) if false_repl else 0.0,
        "mean_frame_ms": mean_ms,
        "fps": (1000.0 / mean_ms) if mean_ms > 0.0 else 0.0,
        "num_frames": len(frames),
    }


def _read_video_frames(video_path: Path, width: int = FRAME_WIDTH) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video clip: {video_path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(resize_to_width(frame, width))
    finally:
        cap.release()
    return frames


def _sample_ranges_from_mask(frame: np.ndarray, mask: np.ndarray) -> tuple[list | None, str]:
    hsv_pixels = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[mask > 0]
    if len(hsv_pixels) == 0:
        return None, "No pixels inside labeled mask"
    hue, sat, val = (int(np.median(hsv_pixels[:, i])) for i in range(3))
    problem = check_cloak_colour(sat, val)
    if problem:
        return None, problem
    return ranges_from_hsv(hue, sat, val), ""


def label_clip(video_path: Path, width: int = FRAME_WIDTH) -> int:
    """Open a clip to mark the Cloak polygon corners on 1 frame and save ground truth."""
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or total < 1:
        print(f"Could not open {video_path}")
        return 1

    points: list[tuple[int, int]] = []
    state = {"closed": False, "frame": None, "index": -1}

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and not state["closed"]:
            points.append((x, y))

    def on_trackbar(_value):
        points.clear()
        state["closed"] = False

    win = "Label the Cloak"
    cv2.namedWindow(win)
    cv2.createTrackbar("frame", win, min(total - 1, EVAL_BG_FRAMES + 10), max(total - 1, 1), on_trackbar)
    cv2.setMouseCallback(win, on_mouse)
    print("Click Cloak corners. Keys: f=close shape | z=undo | c=clear | s=save | q=quit")

    while True:
        idx = cv2.getTrackbarPos("frame", win)
        if idx != state["index"] or state["frame"] is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok:
                state["frame"] = resize_to_width(frame, width)
                state["index"] = idx
        if state["frame"] is None:
            break

        canvas = state["frame"].copy()
        if state["closed"] and len(points) >= 3:
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [np.array(points, np.int32)], (0, 255, 0))
            canvas = cv2.addWeighted(overlay, 0.4, canvas, 0.6, 0)
        for pt in points:
            cv2.circle(canvas, pt, 4, (0, 0, 255), -1)
        if len(points) > 1:
            cv2.polylines(canvas, [np.array(points, np.int32)], state["closed"], (0, 255, 255), 2)
        cv2.imshow(win, canvas)

        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        if key == ord("f") and len(points) >= 3:
            state["closed"] = True
        elif key == ord("z") and points:
            points.pop()
            state["closed"] = False
        elif key == ord("c"):
            points.clear()
            state["closed"] = False
        elif key == ord("s") and len(points) >= 3:
            mask = polygon_to_mask(points, state["frame"].shape[:2])
            mask_path, json_path = save_ground_truth(video_path, state["index"], mask)
            print(f"Saved {mask_path.name} and {json_path.name}")
            break

    cap.release()
    cv2.destroyAllWindows()
    return 0


def evaluate_video(
    video_path: Path,
    sample_colour: bool = True,
    smallest: bool = False,
    width: int = FRAME_WIDTH,
) -> dict:
    """Evaluate one video clip whose first 15 frames show the empty Background."""
    mask_path = video_path.with_name(f"{video_path.stem}_mask.png")
    json_path = video_path.with_name(f"{video_path.stem}_gt.json")
    if not mask_path.exists():
        return {"clip": video_path.name, "error": "no *_mask.png (run --label first)"}

    frames = _read_video_frames(video_path, width=width)
    if len(frames) <= EVAL_BG_FRAMES:
        return {"clip": video_path.name, "error": f"needs more than {EVAL_BG_FRAMES} frames"}

    truth = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    truth = cv2.resize(truth, (frames[0].shape[1], frames[0].shape[0]), interpolation=cv2.INTER_NEAREST)

    index = len(frames) // 2
    if json_path.exists():
        index = int(json.loads(json_path.read_text(encoding="utf-8")).get("frame", index))
    index = min(max(index, EVAL_BG_FRAMES), len(frames) - 1)

    hsv_ranges = None
    if sample_colour:
        hsv_ranges, problem = _sample_ranges_from_mask(frames[index], truth)
        if hsv_ranges is None:
            return {"clip": video_path.name, "error": f"colour rejected: {problem}"}

    background = average_background(frames[:EVAL_BG_FRAMES])
    window_frames = frames[EVAL_BG_FRAMES:index + 1]
    gt_masks: list[np.ndarray | None] = [None] * (len(window_frames) - 1) + [truth]
    result = evaluate_clip(window_frames, gt_masks, background, hsv_ranges=hsv_ranges, smallest=smallest)
    return {"clip": video_path.name, "frame": index, **result}


def evaluate_folder(folder: Path, sample_colour: bool = True, smallest: bool = False) -> list[dict]:
    """Evaluate all video clips in `folder`, print a table, and save evaluation_results.csv."""
    videos = sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS)
    results = [evaluate_video(v, sample_colour=sample_colour, smallest=smallest) for v in videos]
    good = [r for r in results if "error" not in r]

    print(f"{'clip':28} {'vanished':>9} {'false repl.':>12} {'ms/frame':>9}")
    for r in results:
        if "error" in r:
            print(f"{r['clip']:28} SKIPPED: {r['error']}")
        else:
            print(f"{r['clip']:28} {r['cloak_vanished_rate']:9.3f} "
                  f"{r['false_replacement_rate']:12.4f} {r['mean_frame_ms']:9.2f}")

    if good:
        print("-" * 62)
        print(f"{'AVERAGE (' + str(len(good)) + ' clips)':28} "
              f"{np.mean([r['cloak_vanished_rate'] for r in good]):9.3f} "
              f"{np.mean([r['false_replacement_rate'] for r in good]):12.4f} "
              f"{np.mean([r['mean_frame_ms'] for r in good]):9.2f}")

    if results:
        out_csv = folder / "evaluation_results.csv"
        fields = ["clip", "frame", "cloak_vanished_rate", "false_replacement_rate", "mean_frame_ms", "fps", "num_frames", "error"]
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)
        print(f"Saved {out_csv}")
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for labeling and evaluating test clips."""
    parser = argparse.ArgumentParser(description="Label and evaluate Invisibility Cloak clips")
    parser.add_argument("--label", type=Path, default=None, help="Mark the Cloak by hand in a clip")
    parser.add_argument("--evaluate", type=Path, default=None, help="Evaluate all clips in a folder")
    parser.add_argument("--smallest", action="store_true", help="Evaluate Smallest Working Version")
    parser.add_argument("--default-colour", action="store_true", help="Use default blue instead of labeled colour")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for labeling and evaluating clips."""
    args = parse_args(argv)
    if args.label is not None:
        return label_clip(args.label)
    if args.evaluate is not None:
        if not args.evaluate.is_dir():
            print(f"Folder not found: {args.evaluate}")
            return 1
        evaluate_folder(args.evaluate, sample_colour=not args.default_colour, smallest=args.smallest)
        return 0
    print("Use --label <clip.mp4> or --evaluate <clips_folder>.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
