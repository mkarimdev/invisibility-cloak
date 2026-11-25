"""Unified version bumper, automatic CHANGELOG.md updater, and git tagger.

Usage:
    python scripts/release.py patch [--dry-run]
    python scripts/release.py minor [--dry-run]
    python scripts/release.py major [--dry-run]
    python scripts/release.py --tag-only
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
VERSION_FILE = ROOT / "VERSION"
CHANGELOG_FILE = ROOT / "CHANGELOG.md"

COMMIT_CATEGORIES = {
    "feat": "Added",
    "fix": "Fixed",
    "docs": "Documentation",
    "refactor": "Changed",
    "perf": "Performance",
    "test": "Tests",
    "chore": "Chore",
}

CONVENTIONAL_RE = re.compile(r"^(?P<type>[a-z]+)(?:\([^)]+\))?:\s+(?P<desc>.+)$")


def run_git(*args: str) -> str:
    """Run a git command in the repository root and return stripped stdout."""
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"git {' '.join(args)} failed")
    return result.stdout.strip()


def read_version() -> tuple[int, int, int]:
    """Parse MAJOR.MINOR.PATCH from VERSION."""
    raw = VERSION_FILE.read_text(encoding="utf-8").strip()
    parts = raw.split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise ValueError(f"Invalid VERSION format: {raw!r}")
    return int(parts[0]), int(parts[1]), int(parts[2])


def bump_semver(current: tuple[int, int, int], level: str) -> str:
    """Return the next SemVer string for patch, minor, or major."""
    major, minor, patch = current
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    raise ValueError(f"Unknown bump level: {level}")


def latest_tag() -> str | None:
    """Return the latest reachable v* tag, or None if no tags exist."""
    try:
        return run_git("describe", "--tags", "--abbrev=0", "--match", "v*")
    except RuntimeError:
        return None


def collect_commits(since_tag: str | None) -> dict[str, list[str]]:
    """Group commit subjects since `since_tag` into changelog categories."""
    rev_range = f"{since_tag}..HEAD" if since_tag else "HEAD"
    try:
        log_output = run_git("log", rev_range, "--pretty=format:%s")
    except RuntimeError:
        return {}

    grouped: dict[str, list[str]] = {}
    for line in log_output.splitlines():
        line = line.strip()
        if not line or line.startswith("chore(release):"):
            continue
        match = CONVENTIONAL_RE.match(line)
        if match:
            category = COMMIT_CATEGORIES.get(match.group("type"), "Other")
            entry = match.group("desc")
        else:
            category = "Other"
            entry = line
        grouped.setdefault(category, []).append(entry)
    return grouped


def format_release_section(version: str, grouped: dict[str, list[str]]) -> str:
    """Render a Markdown changelog section for the given version."""
    lines = [f"## [{version}] - {date.today().isoformat()}", ""]
    if not grouped:
        lines.extend(["### Chore", "- Release maintenance.", ""])
        return "\n".join(lines)

    for category, items in grouped.items():
        lines.append(f"### {category}")
        for item in items:
            lines.append(f"- {item}")
        lines.append("")
    return "\n".join(lines)


def prepend_changelog(section: str) -> None:
    """Insert a new release section immediately above the first existing release."""
    content = CHANGELOG_FILE.read_text(encoding="utf-8")
    marker = "\n## ["
    if marker in content:
        head, tail = content.split(marker, 1)
        updated = f"{head}\n{section}\n## [{tail}"
    else:
        updated = f"{content.rstrip()}\n\n{section}\n"
    CHANGELOG_FILE.write_text(updated, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Bump version, update CHANGELOG.md, and tag.")
    parser.add_argument(
        "level",
        nargs="?",
        choices=["patch", "minor", "major"],
        help="SemVer component to increment.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print changes without writing.")
    parser.add_argument(
        "--tag-only",
        action="store_true",
        help="Create git tag for the current VERSION without bumping.",
    )
    args = parser.parse_args()

    if args.tag_only:
        version_str = VERSION_FILE.read_text(encoding="utf-8").strip()
        tag = f"v{version_str}"
        if args.dry_run:
            print(f"[dry-run] Would create git tag {tag}")
            return 0
        run_git("tag", "-a", tag, "-m", f"Release {tag}")
        print(f"Created tag {tag}")
        return 0

    if not args.level:
        parser.error("Provide a bump level (patch|minor|major) or --tag-only.")

    next_version = bump_semver(read_version(), args.level)
    section = format_release_section(next_version, collect_commits(latest_tag()))

    if args.dry_run:
        print(f"[dry-run] Next version: {next_version}\n")
        print(section)
        return 0

    VERSION_FILE.write_text(f"{next_version}\n", encoding="utf-8")
    prepend_changelog(section)
    run_git("add", str(VERSION_FILE), str(CHANGELOG_FILE))
    run_git("commit", "-m", f"chore(release): v{next_version}")
    run_git("tag", "-a", f"v{next_version}", "-m", f"Release v{next_version}")
    print(f"Released v{next_version}. Push with: git push origin main --tags")
    return 0


if __name__ == "__main__":
    sys.exit(main())
