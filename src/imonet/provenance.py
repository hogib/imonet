"""The record a run writes about itself: command, parameters, commit,
package versions and the hashes of the files it read."""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(*args: str) -> str | None:
    here = Path(__file__).resolve().parent
    try:
        return subprocess.run(["git", "-C", str(here), *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _version(module: str) -> str | None:
    try:
        return version(module)
    except PackageNotFoundError:
        return None


def record(parameters: dict, inputs: list[Path | str], argv: list[str] | None = None,
           modules: tuple[str, ...] = ("numpy", "pandas", "torch")) -> dict:
    """`inputs` are hashed; a path that does not exist is recorded as None."""
    status = git("status", "--porcelain")
    return {
        "argv": list(sys.argv if argv is None else argv),
        "parameters": parameters,
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(status) if status is not None else None,
        "versions": {"python": platform.python_version(), **{m: _version(m) for m in modules}},
        "inputs": {str(p): (sha256(p) if Path(p).is_file() else None) for p in inputs},
    }
