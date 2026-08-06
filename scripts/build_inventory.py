#!/usr/bin/env python3
# Copyright 2026 Nathan Ray
# SPDX-License-Identifier: Apache-2.0

"""Write a deterministic SHA-256 inventory for the public release files."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("evidence/SHA256SUMS"))
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    output = (root / args.output).resolve() if not args.output.is_absolute() else args.output.resolve()
    result = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, check=True, stdout=subprocess.PIPE
    )
    paths = sorted(
        root / item.decode("utf-8")
        for item in result.stdout.split(b"\0")
        if item and (root / item.decode("utf-8")).resolve() != output
    )
    lines = [f"{_hash(path)}  {path.relative_to(root).as_posix()}" for path in paths]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines)} hashes to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
