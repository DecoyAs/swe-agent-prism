"""Recreate the benchmark fixtures (base worktrees, venvs, held-out tests).

Usage:
    python bench/setup.py --work-root C:/Temp/prism-bench

The base worktrees and venvs live outside the repository; the held-out test
files are committed under ``bench/heldout/<task>/`` (extracted verbatim from
each PR's merged ``tests/`` file; see ``tasks.json`` for the commits).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
EXTRA_DEPS = {
    "attrs-1592": ["hypothesis", "pympler", "cloudpickle"],
    "click-3902": [],
}


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", required=True)
    ap.add_argument("--tasks-file", default=str(BENCH_DIR / "tasks.json"))
    ap.add_argument("--only", action="append", default=[])
    args = ap.parse_args(argv)

    work = Path(args.work_root).resolve()
    work.mkdir(parents=True, exist_ok=True)
    tasks = json.loads(Path(args.tasks_file).read_text(encoding="utf-8"))
    if args.only:
        tasks = [t for t in tasks if t["id"] in args.only]

    uv = shutil.which("uv")
    for task in tasks:
        tid = task["id"]
        repo_dir = work / "repos" / tid
        if not repo_dir.exists():
            run(
                [
                    "git",
                    "clone",
                    "--quiet",
                    "--filter=blob:none",
                    f"https://github.com/{task['repo']}.git",
                    str(repo_dir),
                ]
            )
        src = work / f"src-{tid}"
        if not src.exists():
            run(["git", "-C", str(repo_dir), "worktree", "add", "--detach", str(src), task["base_commit"]])

        heldout = work / "heldout" / tid
        heldout.mkdir(parents=True, exist_ok=True)
        for path in sorted((BENCH_DIR / "heldout" / tid).glob("*.py")):
            shutil.copyfile(path, heldout / path.name)

        venv = work / f"venv-{tid}"
        if not venv.exists():
            if uv:
                run([uv, "venv", "--python", "3.11", "--quiet", str(venv)])
            else:
                run([sys.executable, "-m", "venv", str(venv)])
        py = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        deps = ["pytest", *EXTRA_DEPS.get(tid, [])]
        if uv:
            run([uv, "pip", "install", "--python", str(py), "--quiet", "-e", str(src), *deps])
        else:
            run([str(py), "-m", "pip", "install", "--quiet", "-e", str(src), *deps])

    print("\nFixtures ready. Run eval (per task and arm):")
    for task in tasks:
        tid = task["id"]
        for arm in ("baseline", "orchestrate"):
            print(
                f"  python bench/run_eval.py --task {tid} --arm {arm} "
                f"--base-dir {work / ('src-' + tid)} --venv-dir {work / ('venv-' + tid)} "
                f"--heldout-dir {work / 'heldout' / tid} --runs-dir {work / 'runs'}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
