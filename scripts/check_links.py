#!/usr/bin/env python3
# Copyright 2026 Nathan Ray
# SPDX-License-Identifier: Apache-2.0

"""Check relative Markdown links without making network requests."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit


LINK = re.compile(r"(?<!!)\[[^\]]+\]\(([^)]+)\)")


def _markdown_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*.md") if ".git" not in path.parts)


def broken_links(root: Path) -> list[str]:
    failures: list[str] = []
    for document in _markdown_files(root):
        text = document.read_text(encoding="utf-8")
        for raw in LINK.findall(text):
            destination = raw.strip().split(maxsplit=1)[0].strip("<>")
            parsed = urlsplit(destination)
            if parsed.scheme or parsed.netloc or destination.startswith("#"):
                continue
            target = (document.parent / unquote(parsed.path)).resolve()
            try:
                target.relative_to(root)
            except ValueError:
                failures.append(f"{document.relative_to(root)}: link leaves repository: {destination}")
                continue
            if not target.exists():
                failures.append(f"{document.relative_to(root)}: missing target: {destination}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    failures = broken_links(root)
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        return 2
    print(f"Internal Markdown links passed across {len(_markdown_files(root))} files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
