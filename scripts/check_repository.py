#!/usr/bin/env python3
# Copyright 2026 Nathan Ray
# SPDX-License-Identifier: Apache-2.0

"""Fail closed on files and text that do not belong in the public repository."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
from pathlib import Path


MAX_FILE_BYTES = 10 * 1024 * 1024
EXCLUDED_DIRECTORIES = {".git", ".venv", ".venv-smoke", "__pycache__", ".pytest_cache", ".ruff_cache"}
BINARY_SUFFIXES = {".png"}


def _joined(*parts: str) -> str:
    return "".join(parts)


FORBIDDEN_TEXT = (
    ("personal home path", _joined("/", "home", "/", "nathan")),
    ("workstation hostname", _joined("think", "-", "tank")),
    ("nonpublic marker", _joined("private", "_", "eval")),
    ("authorship phrase", _joined("generated", " by ", "ai")),
    ("authorship phrase", _joined("made", " by ", "ai")),
    ("authorship phrase", _joined("ai", "-generated")),
    ("authorship phrase", _joined("ai", " authored")),
    ("authorship phrase", _joined("ai", " pair")),
)

SECRET_PATTERNS = {
    "GitHub token": re.compile(rb"gh[pousr]_[A-Za-z0-9]{32,}"),
    "Hugging Face token": re.compile(rb"hf_[A-Za-z0-9]{30,}"),
    "AWS access key": re.compile(rb"AKIA[0-9A-Z]{16}"),
    "private key": re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}


def _tracked_files(root: Path) -> list[Path]:
    git_directory = root / ".git"
    if git_directory.exists():
        result = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=root,
            check=True,
            stdout=subprocess.PIPE,
        )
        return [root / name.decode("utf-8") for name in result.stdout.split(b"\0") if name]
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and not any(part in EXCLUDED_DIRECTORIES for part in path.relative_to(root).parts)
    )


def inspect_repository(root: Path) -> list[str]:
    failures: list[str] = []
    for path in _tracked_files(root):
        relative = path.relative_to(root)
        if path.is_symlink():
            failures.append(f"symlink is not allowed: {relative}")
            continue
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            failures.append(f"file exceeds 10 MiB: {relative} ({size} bytes)")
            continue
        data = path.read_bytes()
        for label, pattern in SECRET_PATTERNS.items():
            if pattern.search(data):
                failures.append(f"{label} pattern in {relative}")
        if path.suffix.lower() in BINARY_SUFFIXES or b"\0" in data:
            continue
        text = data.decode("utf-8", errors="replace").casefold()
        for label, needle in FORBIDDEN_TEXT:
            if needle.casefold() in text:
                failures.append(f"{label} in {relative}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    failures = inspect_repository(root)
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        return 2
    print(f"Repository policy passed for {len(_tracked_files(root))} files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
