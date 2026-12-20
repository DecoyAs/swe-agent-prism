"""The PRISM orchestration loop, grafted onto SWE-agent.

SWE-agent stays the harness: its agent loop, tools, environment and model layer
do the actual work. This module only adds PRISM's orchestration on top:

* a plan file (``PLAN.md``) decomposed into subtasks with owned globs and
  dependencies,
* two layers: ``single`` (one worker, whole task, owns ``**``) and
  ``orchestrate`` (one worker run per subtask, in dependency order),
* attempts/rounds with failure feedback and an escalate model on retries,
* a verification gate after every subtask (repo tests + scoped held-out tests)
  and a plan-final gate, and
* an append-only timeline with per-attempt cost/call deltas.

Ported from PRISM (MIT, (c) Atharva Shete); the provider, egress ledger and
content-addressed checkpoint store are intentionally left out of this graft.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from .config import ProjectConfig, load_project_config
from .files import snapshot_files
from .models import Node, Plan, PlannerResult, PlanTask, SubtaskRunResult, Verification
from .plan import (
    PlanError,
    load_plan,
    load_state,
    plan_digest,
    ready_tasks,
    render_plan_md,
    set_task_status,
    validate_plan,
    write_plan_md,
)
from .timeline import append_node, head as head_node, read_nodes, total_calls, total_cost
from .verify import verify

Logger = Callable[[str], None]
Planner = Callable[[str], PlannerResult]


class SubtaskRunner(Protocol):
    """Runs one subtask attempt through the harness and reports cost/calls."""

    def run(
        self,
        task: PlanTask,
        *,
        workspace: Path,
        feedback: str | None,
        attempt: int,
        role: str,
        model: str = "",
    ) -> SubtaskRunResult: ...


@dataclass
class RunResult:
    ok: bool
    status: str  # done | failed | runner_error
    plan: Plan
    verification: Verification | None
    cost_usd: float
    calls: int
    head: Node | None
    receipts: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------
def plan_from_json_text(text: str) -> Plan:
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", raw)
        raw = re.sub(r"```\s*$", "", raw).strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        raise PlanError(f"planner did not return JSON: {text[:200]!r}")
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError as exc:
        raise PlanError(f"planner returned invalid JSON: {exc}") from exc
    return plan_from_dict(data)


def plan_from_dict(data: object) -> Plan:
    if not isinstance(data, dict) or not isinstance(data.get("tasks"), list):
        raise PlanError("planner JSON must be an object with a `tasks` list")
    title = str(data.get("title") or "Untitled plan").strip()
    tasks: list[PlanTask] = []
    for i, raw in enumerate(data["tasks"]):
        if not isinstance(raw, dict):
            raise PlanError(f"task {i + 1} is not an object")
        if "title" not in raw or "goal" not in raw:
            raise PlanError(f"task {i + 1} needs both `title` and `goal`")
        tasks.append(
            PlanTask(
                id=str(raw.get("id") or f"t{i + 1}"),
                title=str(raw["title"]),
                goal=str(raw["goal"]),
                owns=[str(x) for x in raw.get("owns", [])],
                do_not_touch=[str(x) for x in raw.get("do_not_touch", [])],
                depends_on=[str(x) for x in raw.get("depends_on", [])],
            )
        )
    plan = Plan(title=title, tasks=tasks)
    errors = validate_plan(plan)
    if errors:
        raise PlanError("planner returned an invalid plan:\n- " + "\n- ".join(errors))
    return plan


def single_task_plan(task: str, *, title: str | None = None) -> Plan:
    """The single-agent mode's one-subtask plan."""
    clean = task.strip() or "Untitled task"
    first = clean.splitlines()[0][:70]
    plan = Plan(
        title=title or first,
        tasks=[
            PlanTask(
                id="t1",
                title=first[:60] or "Complete the task",
                goal=clean,
                owns=["**"],
                do_not_touch=[],
                depends_on=[],
            )
        ],
    )
    errors = validate_plan(plan)
    if errors:
        raise PlanError("invalid single-task plan: " + "; ".join(errors))
    return plan


def generate_plan(
    workspace: Path,
    task: str,
    planner: Planner,
    *,
    write: bool = True,
) -> Plan:
    """Ask the planner model for a plan, validate it, write ``PLAN.md``.

    The planner call's cost/calls are recorded on the timeline whether or not
    the plan parses, so spend is never silently dropped.
    """
    workspace = Path(workspace)
    result = planner(task)
    try:
        plan = plan_from_json_text(result.text)
    except PlanError as exc:
        append_node(
            workspace,
            reason=f"planner produced an invalid plan: {exc}",
            status="failed",
            cost_delta=result.cost_usd,
            calls_delta=result.calls,
        )
        raise
    if write:
        write_plan_md(workspace, plan)
    append_node(
        workspace,
        reason=f"planner: {plan.title}",
        status="planned",
        cost_delta=result.cost_usd,
        calls_delta=result.calls,
    )
    return plan


# ---------------------------------------------------------------------------
# Running a plan
# ---------------------------------------------------------------------------
def run_plan(
    workspace: Path,
    runner: SubtaskRunner,
    *,
    project: ProjectConfig | None = None,
    layer: str | None = None,
    rounds: int | None = None,
    log: Logger | None = None,
) -> RunResult:
    """Run ``PLAN.md`` in *workspace* with *runner* as the worker backend."""
    workspace = Path(workspace).resolve()
    echo = log or (lambda _msg: None)
    if project is None:
        project = load_project_config(workspace)
    mode = layer or project.layer
    if mode not in ("single", "orchestrate"):
        raise ValueError(f"layer must be single|orchestrate, got {mode!r}")
    n_rounds = int(project.rounds if rounds is None else rounds)
    if n_rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {n_rounds}")

    plan = load_plan(workspace)
    digest = plan_digest(plan)

    if not read_nodes(workspace):
        append_node(workspace, reason="plan loaded", status="planned")

    receipts: list[str] = []
    last_verification: Verification | None = None
    saw_runner_error = False

    def finish(status: str, ok: bool) -> RunResult:
        nodes = read_nodes(workspace)
        return RunResult(
            ok=ok,
            status=status,
            plan=plan,
            verification=last_verification,
            cost_usd=total_cost(nodes),
            calls=total_calls(nodes),
            head=head_node(workspace),
            receipts=list(receipts),
        )

    def run_one(task: PlanTask, *, owns: list[str]) -> bool:
        nonlocal last_verification, saw_runner_error
        feedback: str | None = None
        for attempt in range(n_rounds):
            role = "worker" if attempt == 0 else "escalate"
            if attempt == 0:
                model = project.worker_model
            else:
                model = project.escalate_model or project.worker_model
            echo(f"[{task.id}] attempt {attempt + 1}/{n_rounds}  ({role} {model or 'config model'})")
            files_before = snapshot_files(workspace)
            try:
                result = runner.run(
                    task,
                    workspace=workspace,
                    feedback=feedback,
                    attempt=attempt,
                    role=role,
                    model=model,
                )
            except Exception as exc:  # keep the orchestrator alive on harness bugs
                result = SubtaskRunResult(error=f"{type(exc).__name__}: {exc}")

            suffix = f" (attempt {attempt + 1})" if attempt > 0 else ""
            if result.error:
                saw_runner_error = True
                echo(f"  runner error: {result.error}")
                append_node(
                    workspace,
                    reason=f"{task.id} {task.title}{suffix}: {result.error[:500]}",
                    status="runner_error",
                    cost_delta=result.cost_usd,
                    calls_delta=result.calls,
                )
                feedback = result.error
                continue

            worker_name = result.model or model or project.worker_model or "worker"
            verification = verify(
                workspace,
                project,
                before=files_before,
                worker_model=worker_name,
                layer=mode,
                cost_usd=result.cost_usd,
                task_id=None if mode == "single" else task.id,
            )
            last_verification = verification
            append_node(
                workspace,
                reason=f"{task.id} {task.title}{suffix}",
                status="done" if verification.passed else "failed",
                cost_delta=result.cost_usd,
                calls_delta=result.calls,
                receipt=verification.receipt,
            )
            receipts.append(verification.receipt)
            echo(f"  {verification.receipt}")
            if verification.passed:
                return True
            feedback = verification.output or verification.summary
        return False

    if mode == "single":
        collapsed = PlanTask(
            id="t1",
            title=plan.title,
            goal="\n".join([f"Plan: {plan.title}", *(f"- {t.title}: {t.goal}" for t in plan.tasks)]),
            owns=["**"],
            do_not_touch=[],
            depends_on=[],
        )
        ok = run_one(collapsed, owns=["**"])
        for task in plan.tasks:
            set_task_status(workspace, task.id, "done" if ok else "failed")
        status = "done" if ok else ("runner_error" if saw_runner_error else "failed")
        return finish(status, ok)

    while True:
        state = load_state(workspace)
        ready = ready_tasks(plan, state)
        if not ready:
            break
        task = ready[0]
        set_task_status(workspace, task.id, "in_progress")
        ok = run_one(task, owns=task.owns)
        if not ok:
            set_task_status(workspace, task.id, "failed")
            return finish("runner_error" if saw_runner_error else "failed", False)
        set_task_status(workspace, task.id, "done")

    all_done = all(load_state(workspace).get(task.id) == "done" for task in plan.tasks)
    if not all_done:
        return finish("failed", False)

    # Plan-final gate: every held-out test in scope, on the finished tree.
    final_verification = verify(
        workspace,
        project,
        worker_model=project.worker_model or "worker",
        layer=mode,
        cost_usd=total_cost(read_nodes(workspace)),
        final=True,
    )
    last_verification = final_verification
    append_node(
        workspace,
        reason="plan verification",
        status="done" if final_verification.passed else "failed",
        receipt=final_verification.receipt,
    )
    receipts.append(final_verification.receipt)
    echo(f"  {final_verification.receipt}")
    return finish("done" if final_verification.passed else "failed", final_verification.passed)


def plan_markdown(plan: Plan) -> str:
    return render_plan_md(plan)
