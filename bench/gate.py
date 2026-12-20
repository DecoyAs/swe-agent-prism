"""Verification gate used by the PRISM orchestration benchmark.

Runs pytest in the workspace root for the scoped repository tests. When the
held-out directory (``tests/_heldout``) has been injected it is collected as
well. The gate uses an external pytest ini so worker edits to the repository's
pytest configuration cannot change how grading runs.

Executed with the task's interpreter; the gate file lives outside the worker
workspace.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _same(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="append", default=[])
    parser.add_argument("--deselect", action="append", default=[])
    parser.add_argument("--pytest-arg", action="append", default=[])
    parser.add_argument("--empty-ini", default="")
    args = parser.parse_args(argv)

    ws = Path.cwd()
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    ini = Path(args.empty_ini) if args.empty_ini else None
    if ini is not None and ini.exists():
        cmd += ["-c", str(ini), "--rootdir", str(ws)]
    cmd += list(args.pytest_arg)
    for nodeid in args.deselect:
        cmd += ["--deselect", nodeid]

    tests = [Path(t) for t in args.test] or [Path("tests")]
    hidden = ws / "tests" / "_heldout"
    has_hidden = hidden.is_dir() and any(hidden.rglob("test_*.py"))
    if has_hidden and not any(_same(t, hidden) or _same(t, Path("tests")) for t in tests):
        tests.append(hidden)
    cmd += [str(t) for t in tests]

    return subprocess.call(cmd, cwd=str(ws))


if __name__ == "__main__":
    raise SystemExit(main())
