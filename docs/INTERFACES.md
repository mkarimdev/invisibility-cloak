# Module Interfaces & Data Contracts

All modules live under `src/` (run via `python -m src.main`) and use **OpenCV BGR** images (`np.ndarray`) unless noted.
Core vision modules must stay **pure** (take `frame` arrays, never open `cv2.VideoCapture` or call `cv2.imshow`) so `Test lead` can run the exact same pipeline on the 20 recorded test clips.

---

## 1. Shared Data Types

| Name | Type / Shape | Range / Format | Notes |
|---|---|---|---|
| `frame` | `np.ndarray (H, W, 3)`, `uint8` | `0..255` (BGR) | Live or video frame |
| `background` | `np.ndarray (H, W, 3)`, `uint8` | `0..255` (BGR) | Stored **Background** of empty room |
| `hsv_ranges` | `list[tuple[tuple[int, int, int], tuple[int, int, int]]]` | OpenCV HSV (`H: 0..179, S: 0..255, V: 0..255`) | List of `(low, high)` bounds (1 for normal colours, 2 for red wrap-around) |
| `raw_mask` | `np.ndarray (H, W)`, `uint8` | `0` or `255` | Binary **Cloak** mask |
| `alpha_mask` | `np.ndarray (H, W)`, `float32` | `0.0 .. 1.0` | Soft mask (`1.0` = foreground/replace, `0.0` = keep) |
| `CloneEntry` | `dict` | `{"image": BGR, "alpha": float32, "created_at": float}` | Stored **Clone** snapshot (`alpha` from `segment_tools.person_prob`) |

---

## 2. Module Contracts (`src/`)

1. **`src/background.py` (Part 1 — Background)**
   - `capture_background(frame: np.ndarray) -> np.ndarray`
   - `update_background(background: np.ndarray, frame: np.ndarray, exclude_mask: np.ndarray | None = None) -> np.ndarray`

2. **`src/cloak_finder.py` (Part 2 — Cloak finder)**
   - `find_cloak_mask(frame: np.ndarray, hsv_ranges: list[tuple[tuple[int, int, int], tuple[int, int, int]]]) -> np.ndarray` → returns `raw_mask` (`uint8`, `0`/`255`).

3. **`src/mask_cleaner.py` (Part 3 — Mask cleaner)**
   - `clean_mask(raw_mask: np.ndarray) -> np.ndarray` → `cv2.morphologyEx` + Gaussian edge blur, returns `alpha_mask` (`float32`, `0.0..1.0`).
   - `blend_cloak(frame: np.ndarray, background: np.ndarray, alpha_mask: np.ndarray) -> np.ndarray` → alpha-blends `background` over `frame` where `alpha_mask > 0`.

4. **`src/clone_maker.py` (Part 4 — Clone maker)**
   - Calls `segment_tools.person_prob(frame)` **only on capture frames** (timer or manual key) to protect live FPS.
   - `capture_clone(frame: np.ndarray, timestamp: float) -> dict` → returns `CloneEntry`.
   - `maybe_capture_clone(clones: list[dict], frame: np.ndarray, now: float, interval_sec: float = 2.0) -> list[dict]`

5. **`src/screen_modes.py` (Part 5 — Screen and modes)**
   - Owns mode state (**Cloak Mode** on/off, **Clone Mode** on/off), key handling (`b`, `t`, `m`, `r`, `q`), HUD bar, and visual effects.
   - `draw_hud(frame: np.ndarray, state: dict) -> np.ndarray`

6. **`src/any_colour.py` (Part 6 — Any colour)**
   - `sample_cloak_colour(frame: np.ndarray, center: tuple[int, int] | None = None, hue_tol: int = 10) -> list[tuple[tuple[int, int, int], tuple[int, int, int]]]` → returns `hsv_ranges` (splits into 2 ranges if hue wraps near `0`/`179`).

7. **`src/trick_recorder.py` (Part 7 — Trick recorder)**
   - Manual `r` toggle writing to `recordings/`, burning a subtle `"Edited video"` corner label into saved frames.
   - `TrickRecorder.toggle(frame_size: tuple[int, int], fps: float)`
   - `TrickRecorder.write(frame: np.ndarray)`

8. **`src/fading_clones.py` (Part 8 — Fading clones)**
   - `render_clones(canvas: np.ndarray, clones: list[dict], now: float, fade_seconds: float = 6.0) -> tuple[np.ndarray, list[dict]]` → draws surviving **Clones** in chronological order (oldest → newest) with decaying alpha and prunes expired ones.

9. **`src/main.py` (Integrator — Part 5 / Live Loop)**
   - Owns `cv2.VideoCapture`, `cv2.imshow`, and `time.perf_counter()` frame-time tracking; wires all modules together.
