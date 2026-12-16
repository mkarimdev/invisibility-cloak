# Invisibility Cloak

Real-time HSV background replacement and temporal player-cloning pipeline in Python and OpenCV.

Hold a brightly coloured cloth in front of the camera to reveal the captured empty-room background, or enable **Clone Mode** to leave fading cut-out copies of the player behind using PP-HumanSeg ONNX segmentation.

---

## Features

- **Empty-room Background Capture:** 2-second countdown (`b`) averaging multiple frames for a clean reference background.
- **Live Colour Calibration (`t`):** Sample any vivid cloak colour from the center reticle, including red hue wrap-around across `0`/`179`, with automatic rejection of dark or neutral cloths.
- **Mask Cleanup & Soft Blending:** Morphological opening/closing (`cv2.morphologyEx`), largest-blob filtering, temporal deque smoothing, Gaussian edge blur, and fast `cv2.blendLinear` compositing.
- **Clone Mode & Fading Clones (`c`, `n`):** Cuts out the player using `human_segmentation_pphumanseg_2023mar.onnx` (`person_prob`) on capture frames only, rendering clones oldest-to-newest with smooth linear fade-out.
- **Trick Recorder (`r`):** Saves local clips with a burned-in `"Edited video"` disclosure label.
- **Camera or Video Input:** Works live from a webcam or on any recorded video file (`--video`), plus a minimal `--smallest` baseline mode.

---

## Setup

Requires **Python 3.10+**.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Usage

```bash
# Live webcam
python run.py

# Recorded video file instead of webcam
python run.py --video path/to/demo.mp4

# Minimal baseline (raw HSV replacement, no morphology/blur/clones)
python run.py --smallest

# Extra options
python run.py --camera 1 --width 640 --no-flip
```

### Controls

| Key | Action |
|---|---|
| `b` | Re-capture empty-room background (2s countdown, averages 10 frames) |
| `t` | Sample cloak colour from the center reticle |
| `m` / `k` | Toggle **Cloak Mode** on/off |
| `c` | Toggle **Clone Mode** on/off |
| `n` | Capture a manual clone snapshot immediately |
| `r` | Start / stop recording (writes to `recordings/` with `"Edited video"` label) |
| `d` | Toggle alpha-mask debug view |
| `q` | Quit |

---

## Project Structure

```text
├── run.py                                    # Simple entry point
├── segment_tools.py                          # ONNX human segmentation (person_prob)
├── human_segmentation_pphumanseg_2023mar.onnx
├── src/
│   ├── main.py                               # Live loop, CLI, FPS tracking, pipeline wiring
│   ├── background.py                         # Background capture, averaging, running update
│   ├── cloak_finder.py                       # HSV colour masking (multi-range support)
│   ├── mask_cleaner.py                       # Morphology, blob filter, smoothing, blur, blend
│   ├── clone_maker.py                        # Timed/manual clone capture + diff fallback
│   ├── fading_clones.py                      # Chronological clone rendering & linear fade
│   ├── any_colour.py                         # Live 't'-key HSV sampling & red wrap-around
│   ├── screen_modes.py                       # Mode state, keybinds, HUD, warnings
│   └── trick_recorder.py                     # Local VideoWriter + 'Edited video' watermark
├── tests/
│   ├── test_cloak.py                         # Unit tests
│   └── evaluate.py                           # Ground-truth labeling & 20-clip evaluation harness
└── docs/
    ├── INTERFACES.md                         # Module contracts & data shapes
    └── LABS_REFERENCE.md                     # Course lab-to-module mapping
```

---

## Testing & Evaluation

Run unit tests:

```bash
python -m unittest discover -s tests -v
```

Run the ground-truth labeling & clip evaluation harness:

```bash
python -m tests.evaluate --help
```

> **Note:** Raw test videos and local recordings (`recordings/`, `*.mp4`, `*.avi`) are gitignored and should not be committed.
