# Contributing

## 1. Git Workflow (GitHub Flow)
1. **Never push directly to `main`.** `main` must stay runnable at all times.
2. Create a branch from `main` for your assigned part:
   ```bash
   git checkout main
   git pull origin main
   git checkout -b part/<part-name>
   ```
3. Keep changes focused on your part. Coordinate with the **Integrator** before changing shared interfaces.
4. Open a Pull Request into `main` using the PR template. **Do not merge your own PR** — `@mkarimdev` reviews and merges all PRs into `main`.

---

## 2. Student-Name Attribution Rule
Per the Capstone Brief (*"Your part has your name in its file or its functions"*):
- Keep module filenames clean and functional (e.g., `cloak_finder.py`).
- Add an `# Owner: <Full Name>` header at the top of your file **and** include your name in your primary function/class or its docstring so ownership is unmistakable during grading.

---

## 3. Commit Messages (Conventional Commits)
Use Conventional Commits so `scripts/release.py` can generate `CHANGELOG.md` automatically:
- `feat: add HSV cloak mask thresholding`
- `fix: handle red hue wrap-around in colour sampler`
- `docs: update test protocol`
- `chore: bump opencv-python version`

---

## 4. Before Opening a PR
- Work inside a `.venv` (`pip install -r requirements.txt`).
- Benchmark frame time on a lab PC using `time.perf_counter()` (especially when running `person_prob` in clone mode).
- Confirm no raw video files (`.mp4`, `.avi`, `.mov`) are staged.
- Log any new edge-case failures for the final 3–5 page report.

---

## 5. Releases
The Integrator cuts releases from `main` using:
```bash
python scripts/release.py patch   # or minor / major
git push origin main --tags
```
