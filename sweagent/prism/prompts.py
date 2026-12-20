"""Prompts used by the orchestration layer (planner and per-subtask worker)."""
from __future__ import annotations

from .models import PlanTask

PLANNER_SYSTEM = (
    "You are the planner of PRISM, a coding harness. Decompose the user's task into "
    "independent subtasks. Each subtask must own disjoint file globs it is allowed to "
    "edit. Tests are read-only. Reply with ONLY a JSON object, no prose, no fences: "
    '{"title": "...", "tasks": [{"id": "t1", "title": "...", "goal": "...", '
    '"owns": ["src/file.py"], "do_not_touch": ["tests/**"], "depends_on": []}]}'
)


def worker_problem_statement(task: PlanTask, *, feedback: str | None = None) -> str:
    """The problem statement handed to SWE-agent for one subtask attempt.

    SWE-agent wraps this in its own instance template; we only supply the task,
    the owned globs and (on retries) the failure output from the gate.
    """
    owns = ", ".join(task.owns) or "(none)"
    dont = ", ".join(task.do_not_touch) or "none"
    lines = [
        f"PRISM subtask {task.id}: {task.title}",
        "",
        "Goal:",
        task.goal,
        "",
        f"Owned globs (only modify files matching these): {owns}",
        f"Do not touch: {dont}. Tests are read-only.",
        "",
        "Make the smallest change that satisfies this subtask. When done, submit your patch.",
    ]
    if feedback:
        lines += ["", "Previous attempt failed:", feedback[-2000:], "", "Fix it."]
    return "\n".join(lines)
