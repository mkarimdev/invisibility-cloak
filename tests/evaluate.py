# Owner: Karim
"""Offline 20-clip evaluation harness for Cloak Vanished Rate, False Replacement Rate, and FPS."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time
from typing import Sequence
import cv2
import numpy as np

from src.cloak_finder import DEFAULT_BLUE_HSV_RANGES, find_cloak_mask
from src.mask_cleaner import blend_cloak, clean_mask, create_mask_history


def _to_bool_mask(mask: np.ndarray) -> np.ndarray:
    """Convert uint8 (0/255) or float32 (0..1) mask into a 2D boolean array."""
    if mask.ndim == 3 and mask.shape[2] == 1:
        mask = mask[:, :, 0]
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {mask.shape}")
    if np.issubdtype(mask.dtype, np.floating):
        return mask >= 0.5
    return mask > 0


def compute_cloak_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, float]:
    """Compute Cloak Vanished Rate and False Replacement Rate against a ground-truth mask."""
    pred_bool = _to_bool_mask(pred_mask)
    gt_bool = _to_bool_mask(gt_mask)
    if pred_bool.shape != gt_bool.shape:
        raise ValueError(
            f"Mask shape mismatch: pred {pred_bool.shape} vs gt {gt_bool.shape}"
        )

    gt_total = int(np.count_nonzero(gt_bool))
    non_cloak_total = int(np.count_nonzero(~gt_bool))

    true_positives = int(np.count_nonzero(pred_bool & gt_bool))
    false_positives = int(np.count_nonzero(pred_bool & ~gt_bool))

    # When no true Cloak pixels exist in the frame, Cloak Vanished Rate defaults to 1.0.
    cloak_vanished_rate = (true_positives / gt_total) if gt_total > 0 else 1.0
    false_replacement_rate = (
        (false_positives / non_cloak_total) if non_cloak_total > 0 else 0.0
    )
    return {
        "cloak_vanished_rate": float(cloak_vanished_rate),
        "false_replacement_rate": float(false_replacement_rate),
    }


def evaluate_clip(
    frames: Sequence[np.ndarray],
    gt_masks: Sequence[np.ndarray | None],
    background: np.ndarray,
    hsv_ranges: list[tuple[tuple[int, int, int], tuple[int, int, int]]] | None = None,
    smallest: bool = False,
) -> dict[str, float | int]:
    """Run the Cloak pipeline on a clip and report accuracy and perf_counter timing."""
    if len(frames) == 0:
        raise ValueError("frames must not be empty")
    if len(frames) != len(gt_masks):
        raise ValueError("frames and gt_masks must have the same length")

    ranges = list(DEFAULT_BLUE_HSV_RANGES) if hsv_ranges is None else hsv_ranges
    history = create_mask_history()
    frame_times_ms: list[float] = []
    vanished_rates: list[float] = []
    false_rates: list[float] = []

    for frame, gt_mask in zip(frames, gt_masks):
        start = time.perf_counter()
        raw_mask = find_cloak_mask(frame, ranges)
        if smallest:
            pred_mask: np.ndarray = raw_mask
            output = frame.copy()
            cloak_pixels = raw_mask > 0
            output[cloak_pixels] = background[cloak_pixels]
        else:
            alpha_mask = clean_mask(raw_mask, history=history)
            pred_mask = alpha_mask
            _ = blend_cloak(frame, background, alpha_mask)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        frame_times_ms.append(elapsed_ms)

        if gt_mask is not None:
            metrics = compute_cloak_metrics(pred_mask, gt_mask)
            vanished_rates.append(metrics["cloak_vanished_rate"])
            false_rates.append(metrics["false_replacement_rate"])

    mean_ms = float(np.mean(frame_times_ms))
    fps = (1000.0 / mean_ms) if mean_ms > 0.0 else 0.0
    return {
        "cloak_vanished_rate": float(np.mean(vanished_rates)) if vanished_rates else 0.0,
        "false_replacement_rate": float(np.mean(false_rates)) if false_rates else 0.0,
        "mean_frame_ms": mean_ms,
        "fps": fps,
        "num_frames": len(frames),
        "num_evaluated_frames": len(vanished_rates),
    }


def _load_mask(path: Path) -> np.ndarray:
    """Load a ground-truth mask from a .npy array or grayscale image."""
    if path.suffix.lower() == ".npy":
        return np.load(path)
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Could not read ground-truth mask: {path}")
    return mask


def _load_video_frames(path: Path) -> list[np.ndarray]:
    """Read all BGR frames from a local video clip."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video clip: {path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    return frames


def _resolve_path(base_dir: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else base_dir / path


def evaluate_manifest(manifest_path: Path, smallest: bool = False) -> list[dict[str, float | int | str]]:
    """Evaluate all clips listed in a JSON manifest file."""
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent
    results: list[dict[str, float | int | str]] = []

    for idx, entry in enumerate(entries, start=1):
        name = str(entry.get("name", f"clip_{idx:02d}"))
        if "video" in entry:
            frames = _load_video_frames(_resolve_path(base_dir, entry["video"]))
        else:
            frames = []
            for f_path in entry["frames"]:
                img = cv2.imread(str(_resolve_path(base_dir, f_path)))
                if img is None:
                    raise FileNotFoundError(f"Could not read frame: {f_path}")
                frames.append(img)

        if "background" in entry:
            bg_path = _resolve_path(base_dir, entry["background"])
            background = cv2.imread(str(bg_path))
            if background is None:
                raise FileNotFoundError(f"Could not read background: {bg_path}")
        else:
            background = frames[0].copy()

        gt_masks: list[np.ndarray | None] = [
            None if m is None else _load_mask(_resolve_path(base_dir, m))
            for m in entry["gt_masks"]
        ]
        hsv_ranges = entry.get("hsv_ranges")
        if hsv_ranges is not None:
            hsv_ranges = [
                (tuple(low), tuple(high)) for low, high in hsv_ranges  # type: ignore[misc]
            ]

        clip_result = evaluate_clip(
            frames=frames,
            gt_masks=gt_masks,
            background=background,
            hsv_ranges=hsv_ranges,
            smallest=smallest,
        )
        results.append({"name": name, **clip_result})

    return results


def _parse_frame_index(path: Path) -> int | None:
    """Extract trailing integer frame index from a filename stem (e.g. gt_010 -> 10)."""
    match = re.search(r"(\d+)$", path.stem)
    return int(match.group(1)) if match is not None else None


def _stem_suffix(path: Path, prefix: str) -> str:
    """Return stem with leading prefix stripped, for fallback stem matching."""
    return path.stem[len(prefix):] if path.stem.startswith(prefix) else path.stem


def _align_gt_masks(
    loaded_frame_paths: list[Path],
    gt_files: list[Path],
) -> list[np.ndarray | None]:
    """Match ground-truth masks to loaded frames by parsed frame index or stem suffix."""
    gt_by_index: dict[int, Path] = {}
    gt_by_suffix: dict[str, Path] = {}
    for gt_path in gt_files:
        idx = _parse_frame_index(gt_path)
        if idx is not None:
            gt_by_index[idx] = gt_path
        gt_by_suffix[_stem_suffix(gt_path, "gt_")] = gt_path

    aligned: list[np.ndarray | None] = []
    for frame_path in loaded_frame_paths:
        idx = _parse_frame_index(frame_path)
        matched = gt_by_index.get(idx) if idx is not None else None
        if matched is None:
            matched = gt_by_suffix.get(_stem_suffix(frame_path, "frame_"))
        aligned.append(_load_mask(matched) if matched is not None else None)
    return aligned


def evaluate_clips_dir(clips_dir: Path, smallest: bool = False) -> list[dict[str, float | int | str]]:
    """Evaluate a directory of clip folders containing frames/video, background, and gt masks."""
    results: list[dict[str, float | int | str]] = []
    for clip_dir in sorted(p for p in clips_dir.iterdir() if p.is_dir()):
        gt_files = sorted(clip_dir.glob("gt_*.png")) + sorted(clip_dir.glob("gt_*.npy"))
        frame_files = sorted(clip_dir.glob("frame_*.png"))
        if not frame_files or not gt_files:
            continue

        frames: list[np.ndarray] = []
        loaded_paths: list[Path] = []
        for f_path in frame_files:
            img = cv2.imread(str(f_path))
            if img is not None:
                frames.append(img)
                loaded_paths.append(f_path)
        if not frames:
            continue

        bg_path = clip_dir / "background.png"
        background = cv2.imread(str(bg_path)) if bg_path.exists() else frames[0].copy()
        gt_masks = _align_gt_masks(loaded_paths, gt_files)
        clip_result = evaluate_clip(
            frames=frames,
            gt_masks=gt_masks,
            background=background,
            smallest=smallest,
        )
        results.append({"name": clip_dir.name, **clip_result})
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the offline 20-clip evaluation harness."""
    parser = argparse.ArgumentParser(description="Evaluate Invisibility Cloak clips")
    parser.add_argument("--manifest", type=Path, default=None, help="Path to JSON clip manifest")
    parser.add_argument("--clips-dir", type=Path, default=None, help="Directory of clip subfolders")
    parser.add_argument("--smallest", action="store_true", help="Evaluate Smallest Working Version")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for offline clip evaluation."""
    args = parse_args(argv)
    if args.manifest is None and args.clips_dir is None:
        print("Provide --manifest <path> or --clips-dir <dir>.")
        return 1

    results = (
        evaluate_manifest(args.manifest, smallest=args.smallest)
        if args.manifest is not None
        else evaluate_clips_dir(args.clips_dir, smallest=args.smallest)
    )
    if not results:
        print("No clips evaluated.")
        return 1

    for item in results:
        print(
            f"{item['name']}: Cloak Vanished Rate={item['cloak_vanished_rate']:.3f}, "
            f"False Replacement Rate={item['false_replacement_rate']:.3f}, "
            f"mean_frame_ms={item['mean_frame_ms']:.2f} ({item['fps']:.1f} FPS)"
        )

    avg_vanished = float(np.mean([r["cloak_vanished_rate"] for r in results]))
    avg_false = float(np.mean([r["false_replacement_rate"] for r in results]))
    avg_ms = float(np.mean([r["mean_frame_ms"] for r in results]))
    print(
        f"Overall ({len(results)} clips): Cloak Vanished Rate={avg_vanished:.3f}, "
        f"False Replacement Rate={avg_false:.3f}, mean_frame_ms={avg_ms:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
