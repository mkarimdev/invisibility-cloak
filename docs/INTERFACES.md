# Module Interfaces & Data Contracts

All core modules live under `src/` (launched via `python run.py` or `python -m src.main`) and use **OpenCV BGR** images (`np.ndarray`) unless noted.
Core vision functions stay **pure** (accepting `frame` arrays, never opening `cv2.VideoCapture` or calling `cv2.imshow`) so the evaluation harness in `tests/evaluate.py` and unit tests in `tests/test_cloak.py` can run the exact same pipeline offline.

---

## 1. Shared Data Types

| Name | Type / Shape | Range / Format | Notes |
|---|---|---|---|
| `frame` | `np.ndarray (H, W, 3)`, `uint8` | `0..255` (BGR) | Live camera or video frame (resized to max width `640`) |
| `background` | `np.ndarray (H, W, 3)`, `uint8` | `0..255` (BGR) | Stored empty-room **Background** |
| `hsv_ranges` | `list[tuple[tuple[int, int, int], tuple[int, int, int]]]` | OpenCV HSV (`H: 0..179, S: 0..255, V: 0..255`) | 1 `(low, high)` band for normal colours, 2 bands for red wrap-around |
| `raw_mask` | `np.ndarray (H, W)`, `uint8` | `0` or `255` | Binary **Cloak** mask |
| `alpha_mask` | `np.ndarray (H, W)`, `float32` | `0.0 .. 1.0` | Soft mask (`1.0` = replace/foreground, `0.0` = keep) |
| `CloneEntry` | `dict` | `{"image": BGR, "alpha": float32, "created_at": float}` | Stored **Clone** snapshot (`alpha` from `segment_tools.person_prob`) |

---

## 2. Module Contracts

1. **`src/background.py` — Background**
   - `capture_background(frame: np.ndarray) -> np.ndarray`
   - `average_background(frames: Sequence[np.ndarray]) -> np.ndarray` — averages empty-room frames into a clean `uint8` BGR background.
   - `update_background(background: np.ndarray, frame: np.ndarray, exclude_mask: np.ndarray | None = None, alpha: float = 0.05) -> np.ndarray`

2. **`src/cloak_finder.py` — Cloak Finder**
   - `DEFAULT_BLUE_HSV_RANGES` — default blue HSV band `((100, 100, 60), (130, 255, 255))`.
   - `find_cloak_mask(frame: np.ndarray, hsv_ranges: list[HsvRange] | None = None) -> np.ndarray` — returns `raw_mask` (`uint8`, `0`/`255`).

3. **`src/mask_cleaner.py` — Mask Cleaner & Blending**
   - `create_mask_history(maxlen: int = 3) -> deque[np.ndarray]`
   - `keep_large_blobs(mask: np.ndarray, ratio: float = 0.25, min_fraction: float = 0.002) -> np.ndarray` — drops small same-colour room noise via connected components.
   - `clean_mask(raw_mask: np.ndarray, history: deque[np.ndarray] | None = None, kernel_size: int = 5, close_size: int = 15, blur_ksize: int = 15) -> np.ndarray` — `cv2.morphologyEx` open/close, blob filter, temporal smoothing, and Gaussian blur → `alpha_mask` (`float32`, `0.0..1.0`).
   - `blend_cloak(frame: np.ndarray, background: np.ndarray, alpha_mask: np.ndarray) -> np.ndarray` — alpha-blends `background` over `frame` via `cv2.blendLinear`.
   - `mask_to_bgr(alpha_mask: np.ndarray) -> np.ndarray` — converts `alpha_mask` to a `uint8` BGR debug view.

4. **`segment_tools.py` — Person Segmentation**
   - `person_prob(img: np.ndarray) -> np.ndarray` — runs `human_segmentation_pphumanseg_2023mar.onnx` via `cv2.dnn` and returns a `float32` `(H, W)` probability map in `0.0..1.0`.

5. **`src/clone_maker.py` — Clone Maker**
   - Calls `segment_tools.person_prob(frame)` **only on capture frames** (timer or manual `n` key) to keep live FPS high; falls back to background differencing if segmentation is unavailable.
   - `has_person(alpha: np.ndarray) -> bool`
   - `capture_clone(frame: np.ndarray, timestamp: float, background: np.ndarray | None = None, segmenter: Segmenter | None = None) -> dict`
   - `maybe_capture_clone(clones: list[dict], frame: np.ndarray, now: float, interval_sec: float = 2.0, background: np.ndarray | None = None, segmenter: Segmenter | None = None) -> list[dict]`

6. **`src/fading_clones.py` — Fading Clones**
   - `render_clones(canvas: np.ndarray, clones: list[dict], now: float, fade_seconds: float = 6.0) -> tuple[np.ndarray, list[dict]]` — prunes expired clones, sorts oldest-to-newest, and blends with linear alpha decay.

7. **`src/any_colour.py` — Any Colour (`t` key)**
   - `check_cloak_colour(sat: int, val: int) -> str` — rejects dark/grey cloths.
   - `ranges_from_hsv(hue: int, sat: int, val: int, hue_tol: int = 10) -> list[HsvRange]` — handles red hue wrap-around across `0`/`179`.
   - `sample_cloak_colour(frame: np.ndarray, center: tuple[int, int] | None = None, hue_tol: int = 10) -> list[HsvRange]`

8. **`src/screen_modes.py` — Screen, HUD & Controls**
   - `create_initial_state(smallest: bool = False, countdown_seconds: float = 2.0, bg_sample_frames: int = 10) -> dict`
   - `trigger_background_capture(state: dict, now: float | None = None) -> dict`
   - `set_warning(state: dict, text: str, now: float | None = None, seconds: float = 4.0) -> None`
   - `apply_sampled_colour(state: dict, frame: np.ndarray, now: float | None = None) -> bool`
   - `handle_key(key: int, state: dict, now: float | None = None, frame: np.ndarray | None = None) -> str | None` — handles `b`, `t`, `m`/`k`, `c`, `n`, `r`, `d`, `q`.
   - `format_hud_text(state: dict, now: float | None = None) -> str`
   - `draw_hud(frame: np.ndarray, state: dict, now: float | None = None) -> np.ndarray`

9. **`src/trick_recorder.py` — Trick Recorder**
   - `add_edited_watermark(frame: np.ndarray) -> np.ndarray` — burns a subtle `"Edited video"` label into the bottom-right corner.
   - `TrickRecorder.toggle(frame_size: tuple[int, int], fps: float = 30.0, output_dir: str | Path = "recordings") -> bool`
   - `TrickRecorder.write(frame: np.ndarray) -> np.ndarray | None`
   - `TrickRecorder.release() -> None`

10. **`src/main.py` & `run.py` — Live Loop & Integrator**
    - `resize_to_width(frame: np.ndarray, width: int = 640) -> np.ndarray`
    - `render_effect(frame: np.ndarray, state: dict, now: float | None = None, manual_snap: bool = False) -> np.ndarray`
    - `process_frame(frame: np.ndarray, state: dict, now: float | None = None) -> np.ndarray`
    - `sync_recorder(recorder: TrickRecorder, frame: np.ndarray, state: dict, fps: float = 30.0, output_dir: str = "recordings") -> None`
    - `parse_args(argv: list[str] | None = None)` / `run_live(...)` / `main(...)` — supports live webcam (`--camera`), recorded video (`--video`), `--smallest`, `--width`, and `--no-flip`.
