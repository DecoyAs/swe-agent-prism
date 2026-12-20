"""Run the paired PRISM benchmark against OpenRouter using ``bench/run_eval.py`` helpers.

Writes the exact same ``result.json``, ``metrics.jsonl``, ``final.patch``, and
``run.log`` schema so ``bench/collect.py`` works unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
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

from openrouter_live import OpenRouterPlanner, OpenRouterRunner, fetch_model_rates  # noqa: E402
from run_eval import (  # noqa: E402
    Metrics,
    _copy_tree,
    _gate_cmd,
    _init_git,
    _patch,
    _summarize_metrics,
    _trim_verification,
    grade_workspace,
)
from sweagent.prism.config import ProjectConfig, save_project_config  # noqa: E402
from sweagent.prism.files import snapshot_files  # noqa: E402
from sweagent.prism.loop import PlanError, generate_plan, run_plan, single_task_plan  # noqa: E402
from sweagent.prism.plan import write_plan_md  # noqa: E402
from sweagent.prism.timeline import read_nodes  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--arm", required=True, choices=["baseline", "orchestrate"])
    ap.add_argument("--tasks-file", default=str(BENCH_DIR / "tasks.json"))
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--venv-dir", required=True)
    ap.add_argument("--heldout-dir", required=True)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--worker-model", default="deepseek/deepseek-v4.1-flash")
    ap.add_argument("--escalate-model", default="deepseek/deepseek-v4.1-flash")
    ap.add_argument("--planner-model", default="deepseek/deepseek-v4.1-flash")
    ap.add_argument("--rounds", type=int, default=0)
    ap.add_argument("--worker-timeout", type=int, default=0)
    ap.add_argument("--planner-timeout", type=int, default=180)
    ap.add_argument("--max-steps", type=int, default=35)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        print("OPENROUTER_API_KEY is not set", file=sys.stderr)
        return 2

    tasks = json.loads(Path(args.tasks_file).read_text(encoding="utf-8"))
    task = next((t for t in tasks if t["id"] == args.task), None)
    if task is None:
        print(f"unknown task {args.task}", file=sys.stderr)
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
    worker_model = args.worker_model
    escalate_model = args.escalate_model
    planner_model = args.planner_model

    model_rates = {m: fetch_model_rates(m) for m in {worker_model, escalate_model, planner_model}}

    run_dir = Path(args.runs_dir).resolve() / task["id"] / args.arm
    if run_dir.exists():
        if not args.force:
            print(f"run dir exists (use --force): {run_dir}", file=sys.stderr)
            return 2

        def _force_rm(func, path, _exc):
            os.chmod(path, stat.S_IWRITE)
            func(path)

        shutil.rmtree(run_dir, onerror=_force_rm)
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

        runner = OpenRouterRunner(
            api_key=api_key,
            venv_dir=venv_dir,
            heldout_files=heldout_files,
            metrics=metrics,
            log_dir=logs,
            model_rates=model_rates,
            default_model=worker_model,
            timeout=worker_timeout,
            max_steps=args.max_steps,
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
            # Flatten newlines so prose lines like "Requirements:" are not misread
            # as PLAN.md metadata keys (parse_plan_text joins goal lines with spaces anyway).
            goal_text = " ".join(line.strip() for line in task["statement"].splitlines() if line.strip())
            plan_obj = single_task_plan(goal_text, title=task["title"])
            write_plan_md(ws, plan_obj)
            inject_heldout()
            log(f"baseline: worker={worker_model} rounds={rounds}")
            run_result = run_plan(ws, runner, project=config, layer="single", rounds=rounds, log=log)
        else:
            planner_ws = run_dir / "planner-workspace"
            _copy_tree(base_dir, planner_ws)
            try:
                planner = OpenRouterPlanner(
                    api_key=api_key,
                    cwd=planner_ws,
                    model=planner_model,
                    rates=model_rates.get(planner_model, (0.0, 0.0)),
                    log_path=logs / "planner.jsonl",
                    timeout=args.planner_timeout,
                    metrics=metrics,
                )
                log(
                    f"orchestrate: planner={planner_model} worker={worker_model} "
                    f"escalate={escalate_model} rounds={rounds}"
                )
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
        "worker_model": f"openrouter/{worker_model}",
        "escalate_model": f"openrouter/{escalate_model}",
        "planner_model": f"openrouter/{planner_model}" if args.arm == "orchestrate" else None,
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
                "cost_usd": metrics_summary["totals"]["cost_usd"],
                "worker_calls": metrics_summary["totals"]["worker_calls"],
                "planner_calls": metrics_summary["totals"]["planner_calls"],
                "worker_attempts": metrics_summary["totals"]["worker_attempts"],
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
