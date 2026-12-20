"""Shared data types for the PRISM orchestration layer grafted onto SWE-agent.

Kept dependency-free (stdlib only) so the orchestration core can be tested
without importing SWE-agent's model/environment stack.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PlanTask:
    id: str
    title: str
    goal: str
    owns: list[str] = field(default_factory=list)
    do_not_touch: list[str] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)


@dataclass
class Plan:
    title: str
    tasks: list[PlanTask]
    source_path: str = "PLAN.md"


@dataclass
class Verification:
    tier: int  # 0 = nothing available, 1 = repo tests, 2 = held-out tests
    passed: bool
    oracle: str  # "none" | "tests" | "heldout"
    summary: str
    receipt: str
    output: str = ""
    test_edits_reverted: list[str] = field(default_factory=list)


@dataclass
class PlannerResult:
    """What a planner model call returned."""

    text: str
    cost_usd: float = 0.0
    calls: int = 0


@dataclass
class SubtaskRunResult:
    """What one worker attempt (one SWE-agent run) returned."""

    cost_usd: float = 0.0
    calls: int = 0
    model: str = ""
    patch: str = ""
    exit_status: str = ""
    error: str | None = None


@dataclass
class Node:
    """One entry in the orchestration timeline (``.prism/nodes.jsonl``)."""

    id: str
    ts: str
    reason: str
    status: str  # planned | done | failed | runner_error
    receipt: str | None = None
    cost_delta: float = 0.0
    calls_delta: int = 0
