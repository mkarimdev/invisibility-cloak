# Invisibility Cloak

Real-time HSV background replacement and temporal player-cloning pipeline in Python and OpenCV (Computational Perception Capstone — Project 8).

---

## Team & Part Ownership (10 Students)

> **Course rule:** Every student owns one part, writes its code, and includes **their name in its file or functions**. One student serves as **Integrator** (while also owning one of the 10 parts) to keep `main` runnable.

| # | Part | Owner | Responsibility |
|---|---|---|---|
| 1 | **Background** | _TBD_ | Films the empty room and keeps it up to date |
| 2 | **Cloak finder** | _TBD_ | HSV colour mask for the cloak |
| 3 | **Mask cleaner** | _TBD_ | `cv2.morphologyEx` cleanup, edge blur, alpha blend |
| 4 | **Clone maker** | _TBD_ | Cuts out the player (`person_prob`) and stores copies |
| 5 | **Screen and modes** | _TBD_ | Modes, keybinds, status bar, visual effects |
| 6 | **Any colour** | _TBD_ | Pick any cloak colour live with the `t` key |
| 7 | **Trick recorder** | _TBD_ | Saves a video of the best vanishing trick |
| 8 | **Fading clones** | _TBD_ | Gradually fades stored clones over time |
| 9 | **Test lead** | _TBD_ | 20 test clips, ground-truth masks, accuracy & speed results |
| 10 | **Report and risks** | _TBD_ | 3–5 page report, failure log, limits, risks & consent |

**Integrator:** _TBD_

---

## Environment Setup (Recommended: always use a `venv`)

Requires **Python 3.10+**. Always isolate dependencies inside a virtual environment:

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

## Collaboration & Versioning

- **Branching:** GitHub Flow — branch `part/<part-name>` off `main` and open a Pull Request into `main`. See [CONTRIBUTING.md](CONTRIBUTING.md).
- **Versioning & Changelog:** Managed via `VERSION`, `CHANGELOG.md`, and `python scripts/release.py`.
- **Course Labs Reference:** [docs/LABS_REFERENCE.md](docs/LABS_REFERENCE.md) and the [Computational Perception Labs site](https://ahmedabdalmontalib.github.io/computational-perception-labs/).
- **Test Videos:** Never commit raw `.mp4`/`.avi`/`.mov` files to Git; share test clips via Google Drive / OneDrive.
