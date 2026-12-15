"""Locate the external benchmark checkouts (e.g. SemBench) that benchmark.yaml declares."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from benchmarks.paths import REPO_ROOT


def resolve_repo(config: dict[str, Any] | None) -> Path | None:
    """Return the external checkout's root, or None when a benchmark declares no repo."""
    if not config:
        return None
    default = config.get("default", "")
    env_var = config.get("env_var")
    raw = (os.environ.get(env_var) if env_var else None) or default
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_absolute():
        # Relative to this repository's root, so `../SemBench` means a sibling checkout.
        path = REPO_ROOT / path
    return path.resolve()


def add_repo_to_syspath(root: Path, python_path: str = ".") -> Path:
    """Put ``root/python_path`` on sys.path so the benchmark's own modules import."""
    target = (root / python_path).resolve()
    entry = str(target)
    if entry not in sys.path:
        sys.path.insert(0, entry)
    return target


def activate(config: dict[str, Any] | None) -> Path | None:
    """Resolve a benchmark's external checkout, make its modules importable, and return its root."""
    root = resolve_repo(config)
    if root is None:
        return None
    add_repo_to_syspath(root, config.get("python_path", "."))
    return root
