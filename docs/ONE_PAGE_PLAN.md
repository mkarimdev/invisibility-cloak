# One-Page Plan — Invisibility Cloak

> **Deliverable #1:** Complete the `_TBD_` owner names below, then export this page to PDF for submission.

---

## 1. Project
**Invisibility Cloak** — A live camera application where a player holds a **Cloak** of one strong colour and vanishes on screen as those pixels reveal the stored **Background** of the empty room. In **Clone Mode**, cut-out **Clones** of the player stay behind as they walk across the room and fade slowly.

## 2. Pipeline
```mermaid
flowchart LR
    Cam["Camera Frame (BGR)"] --> Bg["1. Background (Empty Room)"]
    Cam --> Cloak["2. Cloak Finder (HSV Mask)"]
    KeyT["6. Any Colour ('t' key)"] --> Cloak
    Cloak --> Clean["3. Mask Cleaner (morphologyEx + Blur)"]
    Clean --> Blend["Alpha Blend Cloak + Background"]
    Bg --> Blend
    Cam --> Clone["4. Clone Maker (person_prob)"]
    Clone --> Fade["8. Fading Clones"]
    Fade --> Blend
    Blend --> UI["5. Screen & Modes + 7. Trick Recorder"]
```

## 3. Parts & Owners (10 Students)
| # | Part | Owner | Owns |
|---|---|---|---|
| 1 | **Background** | _TBD_ | Captures the empty room (`b` / startup) and keeps **Background** up to date outside masked regions |
| 2 | **Cloak finder** | _TBD_ | Computes the HSV colour mask for the **Cloak** |
| 3 | **Mask cleaner** | _TBD_ | Cleans holes/specks (`cv2.morphologyEx`), softens edges, and alpha-blends with **Background** |
| 4 | **Clone maker** | _TBD_ | Cuts out the player (`person_prob`) on a timer/key and stores **Clones** in order |
| 5 | **Screen and modes** | _TBD_ | **Cloak Mode** / **Clone Mode** toggles, keybinds, HUD bar, and effects |
| 6 | **Any colour** | _TBD_ | Samples any **Cloak** colour live with the `t` key |
| 7 | **Trick recorder** | _TBD_ | Manual `r` toggle saving vanishing clips with an `"Edited video"` label |
| 8 | **Fading clones** | _TBD_ | Gradually fades stored **Clones** over time |
| 9 | **Test lead** | _TBD_ | 20 test clips, hand-marked ground truth, accuracy & `time.perf_counter()` speed results |
| 10 | **Report and risks** | _TBD_ | 3–5 page report, failure log, limits, risks, and participant consent |

**Integrator:** _TBD_ (also owns one part above; reviews/merges PRs into `main`).

## 4. Test
- **Dataset:** 20 short clips recorded with different **Cloak** cloths and lighting conditions (stored on Drive, not in Git).
- **Ground Truth:** Before running the program, mark by hand where the **Cloak** is in **1 frame of each clip**.
- **Metrics:**
  - **Cloak Vanished Rate:** Share of true-**Cloak** pixels replaced by **Background**.
  - **False Replacement Rate:** Share of non-**Cloak** pixels wrongly replaced by **Background**.
  - **Speed:** Frame processing time measured with `time.perf_counter()` on a lab PC.

## 5. Risks & Consent
- **Failure modes:** Changing room lighting breaks **Background** matching; objects/clothes matching the **Cloak** colour also vanish; `person_prob` can be slow or uncertain in poor light.
- **Misuse & disclosure:** Saved/shared outputs automatically carry an `"Edited video"` corner label so edited clips are never passed off as unedited.
- **Consent:** Only people who agreed appear in recordings and tests; no clips are kept without agreement.

## 6. Smallest Working Version
A still camera on a firm stand and one strong-coloured cloth. Pixels matching the default **Cloak** HSV range show the stored **Background** live.
