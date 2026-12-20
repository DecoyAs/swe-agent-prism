"""``sweagent prism`` command line: plan, run, status, timeline, verify.

A thin wrapper around the orchestration loop. SWE-agent's own settings are
passed through to its config loader: give ``--swe-config FILE`` (repeatable) or
any SWE-agent CLI flag (e.g. ``--agent.model.name openai/gpt-4o``).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .config import ConfigError, load_project_config
from .loop import generate_plan, run_plan, single_task_plan
from .plan import (
    PLAN_FILENAME,
    PlanError,
    load_plan,
    load_state,
    plan_digest,
    render_plan_md,
    write_plan_md,
)
from .sweagent_runner import SWEAgentSubtaskRunner, build_run_config, planner_from_config
from .timeline import read_nodes, total_calls, total_cost
from .verify import verify


def _add_workspace(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--workspace", default=".", help="target repository (default: current directory)")


def _add_swe_config(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--swe-config",
        action="append",
        default=[],
        type=Path,
        metavar="FILE",
        help="SWE-agent YAML config (repeatable); unknown args are forwarded to SWE-agent",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sweagent prism",
        description="PRISM orchestration on top of SWE-agent: PLAN.md subtasks, gates, escalation rounds, timeline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="ask the planner for PLAN.md (or use --single offline)")
    _add_workspace(p_plan)
    _add_swe_config(p_plan)
    p_plan.add_argument("--task", nargs="+", required=True, help="the task to decompose")
    p_plan.add_argument("--single", action="store_true", help="write a one-subtask plan without calling a model")
    p_plan.add_argument("--planner-model", default=None, help="override the planner model name")
    p_plan.add_argument("--force", action="store_true", help="overwrite an existing PLAN.md")

    p_run = sub.add_parser("run", help="run PLAN.md subtask by subtask (or in single layer)")
    _add_workspace(p_run)
    _add_swe_config(p_run)
    p_run.add_argument("--task", nargs="+", default=None, help="generate PLAN.md from this task first")
    p_run.add_argument("--layer", choices=["single", "orchestrate"], default=None)
    p_run.add_argument("--rounds", type=int, default=None, help="attempts per subtask (default: project config)")
    p_run.add_argument("--planner-model", default=None, help="override the planner model name")
    p_run.add_argument("--force", action="store_true", help="overwrite an existing PLAN.md when --task is given")

    p_status = sub.add_parser("status", help="show plan state, head node and spend")
    _add_workspace(p_status)
    p_status.add_argument("--json", action="store_true")

    p_timeline = sub.add_parser("timeline", help="print the node timeline")
    _add_workspace(p_timeline)
    p_timeline.add_argument("--json", action="store_true")

    p_verify = sub.add_parser("verify", help="run the verification gate now")
    _add_workspace(p_verify)
    p_verify.add_argument("--task-id", default=None, help="scope task-level held-out tests to this subtask")
    p_verify.add_argument("--final", action="store_true", help="include every held-out test")
    p_verify.add_argument("--layer", choices=["single", "orchestrate"], default=None)
    p_verify.add_argument("--worker-model", default=None)

    return parser


def _err(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 1


def _config_files(args: argparse.Namespace) -> list[Path]:
    return list(args.swe_config or [])


def _cmd_plan(args: argparse.Namespace, unknown: list[str]) -> int:
    ws = Path(args.workspace).resolve()
    plan_path = ws / PLAN_FILENAME
    if plan_path.exists() and not args.force:
        return _err(f"{PLAN_FILENAME} already exists (use --force to overwrite)")
    task = " ".join(args.task)
    if args.single:
        plan = single_task_plan(task)
        write_plan_md(ws, plan)
    else:
        config = build_run_config(_config_files(args), unknown)
        planner = planner_from_config(config, planner_model=args.planner_model)
        plan = generate_plan(ws, task, planner, write=True)
    print(render_plan_md(plan), end="")
    print(f"wrote {PLAN_FILENAME}  (digest {plan_digest(plan)})")
    print("nothing executed - review/edit PLAN.md, then: sweagent prism run")
    return 0


def _cmd_run(args: argparse.Namespace, unknown: list[str]) -> int:
    ws = Path(args.workspace).resolve()
    project = load_project_config(ws)
    layer = args.layer or project.layer
    plan_path = ws / PLAN_FILENAME
    task = " ".join(args.task) if args.task else ""

    if task:
        if plan_path.exists() and not args.force:
            return _err(
                f"{PLAN_FILENAME} already exists (edit it, or pass --force to regenerate from --task)"
            )
        config = build_run_config(_config_files(args), unknown)
        if layer == "single":
            plan = single_task_plan(task)
            write_plan_md(ws, plan)
        else:
            planner = planner_from_config(config, planner_model=args.planner_model)
            plan = generate_plan(ws, task, planner, write=True)
        print(render_plan_md(plan), end="")
    else:
        if not plan_path.exists():
            return _err(
                f"no {PLAN_FILENAME} in {ws} - create one with "
                "`sweagent prism plan --task \"<task>\"`, or pass --task to run"
            )
        config = build_run_config(_config_files(args), unknown)

    print(f"prism run · layer={layer} · plan digest {plan_digest(load_plan(ws))}")
    runner = SWEAgentSubtaskRunner(config)
    result = run_plan(ws, runner, project=project, layer=layer, rounds=args.rounds, log=print)
    nodes = read_nodes(ws)
    head = f"head {result.head.id}" if result.head else "no node"
    print(f"== {result.status} · cost ${result.cost_usd:.4f} · {result.calls} calls · {len(nodes)} nodes · {head}")
    if result.verification is not None:
        print(f"   receipt: {result.verification.receipt}")
    return 0 if result.ok else 1


def _status_payload(ws: Path) -> dict:
    nodes = read_nodes(ws)
    head = nodes[-1] if nodes else None
    payload: dict = {
        "workspace": str(ws),
        "plan": None,
        "head": asdict(head) if head else None,
        "cost_usd": total_cost(nodes),
        "calls": total_calls(nodes),
        "nodes": len(nodes),
    }
    if (ws / PLAN_FILENAME).exists():
        plan = load_plan(ws)
        state = load_state(ws)
        payload["plan"] = {
            "title": plan.title,
            "digest": plan_digest(plan),
            "tasks": [
                {
                    "id": task.id,
                    "title": task.title,
                    "goal": task.goal,
                    "owns": task.owns,
                    "do_not_touch": task.do_not_touch,
                    "depends_on": task.depends_on,
                    "status": state.get(task.id, "pending"),
                }
                for task in plan.tasks
            ],
        }
    return payload


def _cmd_status(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve()
    payload = _status_payload(ws)
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print(f"workspace: {ws}")
    plan = payload["plan"]
    if plan is None:
        print("plan:      none")
    else:
        print(f"plan:      {plan['title']} (digest {plan['digest']})")
        for task in plan["tasks"]:
            deps = f"  <- {', '.join(task['depends_on'])}" if task["depends_on"] else ""
            print(f"  {task['id']:<4} {task['status']:<11} {task['title']}{deps}")
    head = payload["head"]
    head_note = f"{head['id']} [{head['status']}] — {head['reason']}" if head else "none"
    print(f"head:      {head_note}")
    print(f"cost:      ${payload['cost_usd']:.4f} · {payload['calls']} calls · {payload['nodes']} nodes")
    return 0


def _cmd_timeline(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve()
    nodes = read_nodes(ws)
    if args.json:
        print(json.dumps([asdict(node) for node in nodes], indent=2, ensure_ascii=False))
        return 0
    if not nodes:
        print("no timeline yet - run `sweagent prism run`")
        return 0
    for node in nodes:
        print(f"{node.id:<4} {node.ts}  {node.status:<12} ${node.cost_delta:.4f}  {node.calls_delta} calls  {node.reason}")
        if node.receipt:
            print(f"     {node.receipt}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve()
    project = load_project_config(ws)
    layer = args.layer or project.layer
    worker = args.worker_model or project.worker_model or "worker"
    result = verify(
        ws,
        project,
        worker_model=worker,
        layer=layer,
        cost_usd=total_cost(read_nodes(ws)),
        task_id=args.task_id,
        final=args.final,
    )
    print(result.receipt)
    print(f"summary: {result.summary}  oracle={result.oracle}  tier={result.tier}  passed={result.passed}")
    return 0 if result.passed else 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args, unknown = parser.parse_known_args(argv if argv is not None else sys.argv[1:])
    if unknown and args.command not in ("plan", "run"):
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")
    try:
        if args.command == "plan":
            return _cmd_plan(args, unknown)
        if args.command == "run":
            return _cmd_run(args, unknown)
        if args.command == "status":
            return _cmd_status(args)
        if args.command == "timeline":
            return _cmd_timeline(args)
        if args.command == "verify":
            return _cmd_verify(args)
    except (PlanError, ConfigError, ValueError, OSError, RuntimeError) as exc:
        return _err(str(exc))
    parser.error(f"unknown command: {args.command}")
    return 2


def run_from_cli(args: list[str] | None = None) -> None:
    sys.exit(main(args))
