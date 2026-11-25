# Course Labs Reference — Invisibility Cloak

Source: [Computational Perception Labs](https://ahmedabdalmontalib.github.io/computational-perception-labs/) and `Capstone-Project-Ideas.pdf` (Project 8).

## Lab-to-Part Mapping

| Lab | Concept / Helper | Used In Part(s) | Link |
|---|---|---|---|
| **Lab 1** | Live camera loop, pixel access, copying image regions | Background, Screen & modes | [Lab 1](https://ahmedabdalmontalib.github.io/computational-perception-labs/#/lab/1) |
| **Lab 2** | HSV colour mask (`cv2.cvtColor`, `cv2.inRange`) and sampling colour with key `t` | Cloak finder, Any colour | [Lab 2](https://ahmedabdalmontalib.github.io/computational-perception-labs/#/lab/2) |
| **Lab 7** | Temporal averaging across frames to keep masks steady | Background, Mask cleaner | [Lab 7](https://ahmedabdalmontalib.github.io/computational-perception-labs/#/lab/7) |
| **Lab 8** | `person_prob` player segmentation and alpha blending | Clone maker, Mask cleaner, Fading clones | [Lab 8](https://ahmedabdalmontalib.github.io/computational-perception-labs/#/lab/8) |

## New Techniques Required Beyond the Labs
- **`cv2.morphologyEx`** (opening / closing) to remove specks and fill holes in the raw HSV cloak mask.
- **Edge softening** via Gaussian blur + alpha blending so the cloak boundary does not look sharp/artificial.
- **Temporal clone buffer** storing cut-out player frames and drawing/fading them in chronological order.
- **Performance budgeting** with `time.perf_counter()` (from Lab 4) so `person_prob` does not drop live FPS below usable speed on lab PCs.
