"""Automated repository guardrails for Invisibility Cloak.

Run locally or in CI:
    python scripts/check_repo.py
"""

from __future__ import annotations

import compileall
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"

PURE_CV_MODULES = {
    "background.py",
    "cloak_finder.py",
    "mask_cleaner.py",
    "any_colour.py",
    "clone_maker.py",
    "fading_clones.py",
}

FORBIDDEN_PURE_CALLS = (
    re.compile(r"\bcv2\.VideoCapture\b"),
    re.compile(r"\bcv2\.imshow\b"),
)

RAW_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
OWNER_RE = re.compile(r"^#\s*Owner:\s*\S+", re.MULTILINE)


def check_raw_videos() -> list[str]:
    """Ensure no raw video files are committed inside the repository."""
    errors: list[str] = []
    for path in ROOT.rglob("*"):
        if ".git" in path.parts or ".venv" in path.parts or "recordings" in path.parts or "output" in path.parts:
            continue
        if path.is_file() and path.suffix.lower() in RAW_VIDEO_EXTS:
            errors.append(f"Raw video file must not be in repo: {path.relative_to(ROOT)}")
    return errors


def check_src_modules() -> list[str]:
    """Validate syntax, # Owner headers, and pure-CV boundaries in src/."""
    if not SRC_DIR.exists():
        return []

    errors: list[str] = []
    if not compileall.compile_dir(str(SRC_DIR), quiet=1):
        errors.append("Python syntax/compileall failed under src/.")

    for py_file in sorted(SRC_DIR.glob("*.py")):
        if py_file.name == "__init__.py":
            continue
        text = py_file.read_text(encoding="utf-8")
        head = "\n".join(text.splitlines()[:15])
        if not OWNER_RE.search(head):
            errors.append(f"{py_file.relative_to(ROOT)}: missing '# Owner: <Full Name>' in top 15 lines.")

        if py_file.name in PURE_CV_MODULES:
            for pattern in FORBIDDEN_PURE_CALLS:
                if pattern.search(text):
                    errors.append(
                        f"{py_file.relative_to(ROOT)}: pure CV module must not call {pattern.pattern} "
                        "(keep capture/display in main.py or screen_modes.py)."
                    )
    return errors


def main() -> int:
    errors = check_raw_videos() + check_src_modules()
    if errors:
        print("Repository check failed:")
        for err in errors:
            print(f"  - {err}")
        return 1
    print("All repository checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
