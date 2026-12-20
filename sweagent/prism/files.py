"""Workspace file walking shared by the verifier and the orchestrator."""
from __future__ import annotations

import os
from pathlib import Path

IGNORED_DIRS = {
    ".prism",
    ".git",
    ".venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}
IGNORED_SUFFIXES = (".pyc", ".pyo")
IGNORED_NAMES = {".DS_Store", "Thumbs.db"}


def iter_files(workspace: Path) -> list[str]:
    """Sorted posix relative paths of non-ignored files under *workspace*."""
    root = Path(workspace)
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
        for name in filenames:
            if name in IGNORED_NAMES or name.endswith(IGNORED_SUFFIXES):
                continue
            full = Path(dirpath) / name
            found.append(full.relative_to(root).as_posix())
    return sorted(found)


def snapshot_files(workspace: Path) -> dict[str, bytes]:
    """In-memory snapshot of every non-ignored file (used to revert test edits)."""
    root = Path(workspace)
    return {rel: (root / rel).read_bytes() for rel in iter_files(root)}
