"""Live paired benchmark: plain single worker vs PRISM orchestration.

For one task/arm this script:
  1. copies a clean base checkout into a fresh workspace (git-initialised),
  2. writes ``.prism/project.json`` naming the external pytest gate,
  3. runs either
       * ``baseline``:    single-task plan, ``run_plan(layer="single")``, or
       * ``orchestrate``: planner -> ``generate_plan`` -> ``run_plan(layer="orchestrate")``
     with the live OpenCode CLI agent (free model) as the worker,
  4. independently grades the final tree with the repo tests and the hidden
     held-out tests from the real PR, and
  5. writes ``result.json``, ``metrics.jsonl``, worker logs and ``final.patch``.

No key is written to the repository or to result files.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from live import OpenCodeCliRunner, OpenCodePlanner, short_model  # noqa: E402
from sweagent.prism.config import ProjectConfig, save_project_config  # noqa: E402
from sweagent.prism.files import snapshot_files  # noqa: E402
from sweagent.prism.loop import PlanError, generate_plan, run_plan, single_task_plan  # noqa: E402
from sweagent.prism.plan import write_plan_md  # noqa: E402
from sweagent.prism.timeline import read_nodes  # noqa: E402

DEFAULT_CLI = r"C:\Users\Atharva\AppData\Roaming\rune-opencode.stable\cli\2.6.6-x64-f91d737a6ff1\opencode-cli.exe"
COPY_IGNORE = {".git", ".venv", "__pycache__", ".pytest_cache", ".prism", ".mypy_cache", ".ruff_cache"}


class Metrics:
    """Append-only JSONL metric ledger (thread-safe within this process)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def record(self, kind: str, **fields) -> None:
        row = {"kind": kind, "ts": time.time(), **fields}
        with self._lock:
            with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _copy_tree(src: Path, dst: Path) -> None:
    def ignore(_dir: str, names: list[str]) -> set[str]:
        return {
            n
            for n in names
            if n in COPY_IGNORE or n.endswith((".pyc", ".pyo"))
        }

    shutil.copytree(src, dst, ignore=ignore)


def _git(ws: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(ws), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GCM_INTERACTIVE": "never"},
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr[-400:]}")
    return (proc.stdout or "").strip()


def _init_git(ws: Path) -> str | None:
    try:
        _git(ws, "init", "-q")
        _git(ws, "config", "user.email", "bench@example.invalid")
        _git(ws, "config", "user.name", "PRISM Bench")
        _git(ws, "config", "core.autocrlf", "false")
        _git(ws, "add", "-A")
        _git(ws, "commit", "-q", "-m", "base")
        return _git(ws, "rev-parse", "HEAD")
    except Exception as exc:  # git is a convenience, never required for grading
        print(f"[warn] git init failed: {exc}", flush=True)
        return None


def _venv_env(workspace: Path, venv_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(workspace / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["VIRTUAL_ENV"] = str(venv_dir)
    scripts = str(venv_dir / ("Scripts" if os.name == "nt" else "bin"))
    env["PATH"] = scripts + os.pathsep + env.get("PATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _gate_cmd(task: dict, py_exe: Path, gate_py: Path, empty_ini: Path) -> list[str]:
    cmd = [str(py_exe), str(gate_py), "--empty-ini", str(empty_ini)]
    for arg in task.get("pytest_args", []):
        cmd.append(f"--pytest-arg={arg}")
    for nodeid in task.get("deselect", []):
        cmd += ["--deselect", nodeid]
    cmd += ["--test", "tests"]
    return cmd


def _parse_counts(output: str) -> dict:
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    summary = ""
    for line in reversed(lines):
        if re.search(r"\d+ (passed|failed|errors?|deselected|skipped)", line):
            summary = line
            break
    if not summary and lines:
        summary = lines[-1]
    counts: dict[str, int] = {}
    for key, pat in (
        ("passed", r"(\d+) passed"),
        ("failed", r"(\d+) failed"),
        ("errors", r"(\d+) errors?"),
        ("skipped", r"(\d+) skipped"),
        ("xfailed", r"(\d+) xfailed"),
        ("xpassed", r"(\d+) xpassed"),
        ("deselected", r"(\d+) deselected"),
        ("warnings", r"(\d+) warnings?"),
    ):
        m = re.search(pat, output)
        if m:
            counts[key] = int(m.group(1))
    return {"summary": summary, "counts": counts}


def _run_gate(
    workspace: Path,
    task: dict,
    py_exe: Path,
    venv_dir: Path,
    gate_py: Path,
    empty_ini: Path,
    targets: list[str],
) -> dict:
    cmd = _gate_cmd(task, py_exe, gate_py, empty_ini)[:-2]  # drop --test tests
    for t in targets:
        cmd += ["--test", t]
    started = time.time()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(workspace),
            env=_venv_env(workspace, venv_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=task.get("test_timeout", 300),
            stdin=subprocess.DEVNULL,
        )
        out = (proc.stdout or "") + (proc.stderr or "")
        code = proc.returncode
    except subprocess.TimeoutExpired as exc:
        out = f"gate timed out: {exc}"
        code = 124
    info = _parse_counts(out)
    info.update(
        {
            "exit": code,
            "passed": code == 0 and info["counts"].get("failed", 0) == 0 and info["counts"].get("errors", 0) == 0,
            "elapsed_s": round(time.time() - started, 2),
            "output_tail": "\n".join(out.splitlines()[-12:]),
        }
    )
    return info


def grade_workspace(
    workspace: Path,
    task: dict,
    heldout_src: Path,
    py_exe: Path,
    venv_dir: Path,
    gate_py: Path,
    empty_ini: Path,
) -> dict:
    """Independent re-grade of the final tree: repo tests, hidden tests, both."""
    hidden = workspace / "tests" / "_heldout"
    shutil.rmtree(hidden, ignore_errors=True)

    repo = _run_gate(workspace, task, py_exe, venv_dir, gate_py, empty_ini, ["tests"])

    hidden.mkdir(parents=True, exist_ok=True)
    for src in sorted(heldout_src.glob("*.py")):
        shutil.copyfile(src, hidden / src.name)
    try:
        hidden_res = _run_gate(
            workspace, task, py_exe, venv_dir, gate_py, empty_ini, ["tests/_heldout"]
        )
        combined = _run_gate(workspace, task, py_exe, venv_dir, gate_py, empty_ini, ["tests"])
    finally:
        shutil.rmtree(hidden, ignore_errors=True)

    return {
        "resolved": combined["exit"] == 0,
        "repo_pass": repo["exit"] == 0,
        "hidden_pass": hidden_res["exit"] == 0,
        "repo": repo,
        "hidden": hidden_res,
        "combined": combined,
    }


def _summarize_metrics(metrics_path: Path) -> dict:
    rows: list[dict] = []
    if metrics_path.exists():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    def tok(row: dict) -> dict:
        t = row.get("tokens") or {}
        return {
            "input": int(t.get("input", 0) or 0),
            "output": int(t.get("output", 0) or 0),
            "reasoning": int(t.get("reasoning", 0) or 0),
            "cache_read": int(t.get("cache_read", 0) or 0),
            "cache_write": int(t.get("cache_write", 0) or 0),
            "in_total": int(t.get("in_total", 0) or 0),
            "out_total": int(t.get("out_total", 0) or 0),
        }

    workers = []
    planner_rows = []
    for row in rows:
        if row.get("kind") == "worker":
            entry = {k: v for k, v in row.items() if k not in ("kind", "ts", "final_text")}
            entry["tokens"] = tok(row)
            entry["final_text_tail"] = str(row.get("final_text", ""))[-500:]
            workers.append(entry)
        elif row.get("kind") == "planner":
            entry = {k: v for k, v in row.items() if k not in ("kind", "ts", "final_text")}
            entry["tokens"] = tok(row)
            planner_rows.append(entry)

    def total_tokens(items: list[dict]) -> dict:
        keys = ("input", "output", "reasoning", "cache_read", "cache_write", "in_total", "out_total")
        return {k: sum(item["tokens"].get(k, 0) for item in items) for k in keys}

    worker_tokens = total_tokens(workers)
    planner_tokens = total_tokens(planner_rows)
    return {
        "planner": planner_rows,
        "worker": workers,
        "totals": {
            "planner_calls": sum(int(e.get("steps", 0) or 0) for e in planner_rows),
            "planner_elapsed_s": round(sum(float(e.get("elapsed_s", 0) or 0) for e in planner_rows), 2),
            "planner_tokens": planner_tokens,
            "worker_calls": sum(int(e.get("steps", 0) or 0) for e in workers),
            "worker_attempts": len(workers),
            "worker_escalated_attempts": sum(1 for e in workers if e.get("role") == "escalate"),
            "worker_elapsed_s": round(sum(float(e.get("elapsed_s", 0) or 0) for e in workers), 2),
            "worker_tokens": worker_tokens,
            "worker_tool_uses": sum(int(e.get("tool_uses", 0) or 0) for e in workers),
            "all_calls": sum(int(e.get("steps", 0) or 0) for e in workers)
            + sum(int(e.get("steps", 0) or 0) for e in planner_rows),
            "all_tokens": {
                k: worker_tokens[k] + planner_tokens[k]
                for k in ("input", "output", "reasoning", "cache_read", "cache_write", "in_total", "out_total")
            },
            "cost_usd": round(
                sum(float(e.get("cost_usd", 0) or 0) for e in workers)
                + sum(float(e.get("cost_usd", 0) or 0) for e in planner_rows),
                6,
            ),
        },
    }


def _patch(
    base_files: dict[str, bytes], workspace: Path
) -> tuple[list[str], int, str]:
    final_files = snapshot_files(workspace)
    ignored = {"PLAN.md"}
    ephemeral = (".hypothesis/", ".coverage", "htmlcov/")

    def _keep(rel: str) -> bool:
        return rel not in ignored and not rel.startswith(ephemeral)

    changed = sorted(
        rel
        for rel in set(base_files) | set(final_files)
        if _keep(rel) and base_files.get(rel) != final_files.get(rel)
    )
    chunks: list[str] = []
    changed_lines = 0
    for rel in changed:
        old = base_files.get(rel)
        new = final_files.get(rel)
        if (old and b"\x00" in old) or (new and b"\x00" in new):
            chunks.append(f"Binary files a/{rel} and b/{rel} differ\n")
            continue
        old_lines = (old or b"").decode("utf-8", "replace").splitlines(keepends=True)
        new_lines = (new or b"").decode("utf-8", "replace").splitlines(keepends=True)
        diff = list(
            difflib.unified_diff(
                old_lines, new_lines, fromfile=f"a/{rel}", tofile=f"b/{rel}"
            )
        )
        changed_lines += sum(
            1
            for ln in diff
            if (ln.startswith("+") or ln.startswith("-"))
            and not ln.startswith(("+++", "---"))
        )
        chunks.extend(diff)
    return changed, changed_lines, "".join(chunks)


def _trim_verification(verification) -> dict | None:
    if verification is None:
        return None
    return {
        "tier": verification.tier,
        "passed": verification.passed,
        "oracle": verification.oracle,
        "summary": verification.summary,
        "receipt": verification.receipt,
        "test_edits_reverted": list(verification.test_edits_reverted),
        "output_tail": "\n".join(verification.output.splitlines()[-12:]),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--arm", required=True, choices=["baseline", "orchestrate"])
    ap.add_argument("--tasks-file", default=str(BENCH_DIR / "tasks.json"))
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--venv-dir", required=True)
    ap.add_argument("--heldout-dir", required=True)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--cli", default=DEFAULT_CLI)
    ap.add_argument("--key-file", default="")
    ap.add_argument("--rounds", type=int, default=0, help="override task rounds")
    ap.add_argument("--worker-timeout", type=int, default=0, help="override task worker_timeout")
    ap.add_argument("--planner-timeout", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    tasks = json.loads(Path(args.tasks_file).read_text(encoding="utf-8"))
    task = next((t for t in tasks if t["id"] == args.task), None)
    if task is None:
        print(f"unknown task {args.task}", file=sys.stderr)
        return 2

    key = ""
    if args.key_file:
        key = Path(args.key_file).read_text(encoding="utf-8").strip()
    if not key:
        key = os.environ.get("OPENCODE_API_KEY", "").strip()
    if not key:
        print("no OpenCode API key: set OPENCODE_API_KEY or pass --key-file", file=sys.stderr)
        return 2

    base_dir = Path(args.base_dir).resolve()
    venv_dir = Path(args.venv_dir).resolve()
    heldout_src = Path(args.heldout_dir).resolve()
    heldout_files = sorted(p for p in heldout_src.glob("*.py") if p.is_file())
    if not heldout_files:
        print(f"no held-out *.py files in {heldout_src}", file=sys.stderr)
        return 2

    py_exe = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    gate_py = BENCH_DIR / "gate.py"
    empty_ini = BENCH_DIR / "empty_pytest.ini"
    rounds = int(args.rounds or task.get("rounds", 2))
    worker_timeout = int(args.worker_timeout or task.get("worker_timeout", 480))
    planner_timeout = int(args.planner_timeout or task.get("planner_timeout", 300))
    worker_model = task["worker_model"]
    escalate_model = task.get("escalate_model", worker_model)
    planner_model = task.get("planner_model", task["worker_model"])

    run_dir = Path(args.runs_dir).resolve() / task["id"] / args.arm
    if run_dir.exists():
        if not args.force:
            print(f"run dir exists (use --force): {run_dir}", file=sys.stderr)
            return 2
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    ws = run_dir / "workspace"
    logs = run_dir / "logs"
    logs.mkdir()

    started_at = datetime.now(timezone.utc).isoformat()
    t_start = time.time()
    errors: list[str] = []
    plan_obj = None
    plan_error: str | None = None
    run_result = None
    base_sha = None
    base_files: dict[str, bytes] = {}

    config = ProjectConfig(
        test_cmd=_gate_cmd(task, py_exe, gate_py, empty_ini),
        test_paths=["tests/**"],
        heldout_dir=".prism/heldout",
        heldout_target="tests/_heldout",
        test_timeout=int(task.get("test_timeout", 300)),
        layer="orchestrate",
        rounds=rounds,
        worker_model=worker_model,
        escalate_model=escalate_model,
    )

    try:
        _copy_tree(base_dir, ws)
        base_files = snapshot_files(ws)
        base_sha = _init_git(ws)
        save_project_config(ws, config)
        metrics = Metrics(run_dir / "metrics.jsonl")

        def log(msg: str) -> None:
            line = f"[{time.strftime('%H:%M:%S')}] [{task['id']}/{args.arm}] {msg}"
            print(line, flush=True)
            with open(run_dir / "run.log", "a", encoding="utf-8", newline="\n") as fh:
                fh.write(line + "\n")

        runner = OpenCodeCliRunner(
            cli=Path(args.cli),
            api_key=key,
            venv_dir=venv_dir,
            heldout_files=heldout_files,
            metrics=metrics,
            log_dir=logs,
            timeout=worker_timeout,
            baseline=(args.arm == "baseline"),
        )

        def inject_heldout() -> None:
            dest = ws / ".prism" / "heldout"
            if dest.exists():
                shutil.rmtree(dest)
            dest.mkdir(parents=True, exist_ok=True)
            for src in heldout_files:
                shutil.copyfile(src, dest / src.name)

        if args.arm == "baseline":
            plan_obj = single_task_plan(task["statement"], title=task["title"])
            write_plan_md(ws, plan_obj)
            inject_heldout()
            log(f"baseline: worker={worker_model} rounds={rounds}")
            run_result = run_plan(
                ws, runner, project=config, layer="single", rounds=rounds, log=log
            )
        else:
            planner_ws = run_dir / "planner-workspace"
            _copy_tree(base_dir, planner_ws)
            try:
                planner = OpenCodePlanner(
                    cli=Path(args.cli),
                    api_key=key,
                    cwd=planner_ws,
                    model=planner_model,
                    log_path=logs / "planner.jsonl",
                    timeout=planner_timeout,
                    metrics=metrics,
                    venv_dir=venv_dir,
                )
                log(f"orchestrate: planner={planner_model} worker={worker_model} escalate={escalate_model} rounds={rounds}")
                try:
                    plan_obj = generate_plan(ws, task["statement"], planner)
                except PlanError as exc:
                    plan_error = str(exc)
                    errors.append(f"planner failed: {plan_error}")
                    log(f"planner failed: {plan_error}")
            finally:
                shutil.rmtree(planner_ws, ignore_errors=True)
            if plan_obj is not None:
                inject_heldout()
                run_result = run_plan(
                    ws, runner, project=config, layer="orchestrate", rounds=rounds, log=log
                )
    except Exception as exc:  # noqa: BLE001
        errors.append(f"harness error: {type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        wall_elapsed = round(time.time() - t_start, 2)

    # Independent grading of the final tree (also when the loop errored/failed).
    try:
        grade = grade_workspace(ws, task, heldout_src, py_exe, venv_dir, gate_py, empty_ini)
    except Exception as exc:  # noqa: BLE001
        grade = {"resolved": False, "error": f"{type(exc).__name__}: {exc}"}
        errors.append(f"grade error: {type(exc).__name__}: {exc}")
    try:
        changed, changed_lines, patch_text = _patch(base_files, ws)
        (run_dir / "final.patch").write_text(patch_text, encoding="utf-8", newline="\n")
    except Exception as exc:  # noqa: BLE001
        changed, changed_lines, patch_text = [], 0, ""
        errors.append(f"patch error: {type(exc).__name__}: {exc}")

    metrics_summary = _summarize_metrics(run_dir / "metrics.jsonl")
    timeline_nodes = []
    if (ws / ".prism" / "nodes.jsonl").exists():
        for node in read_nodes(ws):
            timeline_nodes.append(
                {
                    "id": node.id,
                    "ts": node.ts,
                    "reason": node.reason,
                    "status": node.status,
                    "receipt": node.receipt,
                    "cost_delta": node.cost_delta,
                    "calls_delta": node.calls_delta,
                }
            )

    plan_summary = None
    if plan_obj is not None:
        plan_summary = {
            "title": plan_obj.title,
            "tasks": [
                {
                    "id": t.id,
                    "title": t.title,
                    "goal": t.goal,
                    "owns": t.owns,
                    "do_not_touch": t.do_not_touch,
                    "depends_on": t.depends_on,
                }
                for t in plan_obj.tasks
            ],
        }

    final_verification = _trim_verification(run_result.verification if run_result else None)
    outcome = {
        "task": task["id"],
        "arm": args.arm,
        "repo": task["repo"],
        "pr": task["pr"],
        "title": task["title"],
        "base_commit": task["base_commit"],
        "merge_commit": task["merge_commit"],
        "base_sha_workspace": base_sha,
        "worker_model": f"opencode/{short_model(worker_model)}",
        "escalate_model": f"opencode/{short_model(escalate_model)}",
        "planner_model": f"opencode/{short_model(planner_model)}" if args.arm == "orchestrate" else None,
        "rounds": rounds,
        "worker_timeout_s": worker_timeout,
        "started_at": started_at,
        "wall_elapsed_s": wall_elapsed,
        "status": run_result.status if run_result else ("planner_failed" if args.arm == "orchestrate" else "error"),
        "ok": bool(run_result.ok) if run_result else False,
        "resolved": bool(grade.get("resolved", False)),
        "grade": grade,
        "final_verification": final_verification,
        "plan": plan_summary,
        "plan_error": plan_error,
        "timeline": {
            "cost_usd": round(run_result.cost_usd, 6) if run_result else 0.0,
            "calls": run_result.calls if run_result else 0,
            "nodes": timeline_nodes,
        },
        "metrics": metrics_summary,
        "changed_files": changed,
        "changed_lines": changed_lines,
        "patch_bytes": len(patch_text.encode("utf-8")),
        "errors": errors,
    }
    (run_dir / "result.json").write_text(
        json.dumps(outcome, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        json.dumps(
            {
                "task": task["id"],
                "arm": args.arm,
                "resolved": outcome["resolved"],
                "status": outcome["status"],
                "wall_elapsed_s": wall_elapsed,
                "worker_calls": metrics_summary["totals"]["worker_calls"],
                "planner_calls": metrics_summary["totals"]["planner_calls"],
                "worker_attempts": metrics_summary["totals"]["worker_attempts"],
                "tokens": metrics_summary["totals"]["all_tokens"],
                "changed_files": changed,
                "errors": errors,
                "run_dir": str(run_dir),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
