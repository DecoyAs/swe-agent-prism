"""Tests for the PRISM orchestration loop grafted onto SWE-agent.

Every test uses a fake ``SubtaskRunner`` (no Docker, WSL or live model calls).
The verification gates run real pytest subprocesses inside tiny tmp workspaces.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from sweagent.prism import loop
from sweagent.prism.config import ProjectConfig, save_project_config
from sweagent.prism.models import (
    Plan,
    PlannerResult,
    PlanTask,
    SubtaskRunResult,
    Verification,
)
from sweagent.prism.plan import (
    PlanError,
    load_plan,
    load_state,
    plan_digest,
    set_task_status,
    write_plan_md,
)
from sweagent.prism.timeline import read_nodes

BROKEN_ADD = "def add(a, b):\n    return a - b\n"
FIXED_ADD = "def add(a, b):\n    return a + b\n"
BROKEN_MUL = "def mul(a, b):\n    return a + b\n"
FIXED_MUL = "def mul(a, b):\n    return a * b\n"
PARTIAL_ADD = (
    "def add(a, b):\n"
    "    if a < 0 or b < 0:\n"
    "        return a - b\n"
    "    return a + b\n"
)

CONFTEST = (
    "import sys\n"
    "from pathlib import Path\n"
    "sys.path.insert(0, str(Path(__file__).parent))\n"
)
VISIBLE_TESTS = (
    "from app.add import add\n"
    "from app.mul import mul\n"
    "\n"
    "\n"
    "def test_zero_add():\n"
    "    assert add(0, 0) == 0\n"
    "\n"
    "\n"
    "def test_zero_mul():\n"
    "    assert mul(0, 0) == 0\n"
)
GLOBAL_HELDOUT = (
    "from app.add import add\n"
    "\n"
    "\n"
    "def test_add_positive():\n"
    "    assert add(2, 3) == 5\n"
)
T1_HELDOUT = (
    "from app.add import add\n"
    "\n"
    "\n"
    "def test_add_negative():\n"
    "    assert add(-1, -2) == -3\n"
)
T2_HELDOUT = (
    "from app.mul import mul\n"
    "\n"
    "\n"
    "def test_mul_positive():\n"
    "    assert mul(2, 3) == 6\n"
)


def _write(ws: Path, rel: str, text: str) -> None:
    path = ws / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def make_ws(tmp_path: Path, *, heldout: bool = True) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    _write(ws, "conftest.py", CONFTEST)
    _write(ws, "app/__init__.py", "")
    _write(ws, "app/add.py", BROKEN_ADD)
    _write(ws, "app/mul.py", BROKEN_MUL)
    _write(ws, "tests/test_visible.py", VISIBLE_TESTS)
    if heldout:
        _write(ws, ".prism/heldout/test_global.py", GLOBAL_HELDOUT)
        _write(ws, ".prism/heldout/t1/test_t1.py", T1_HELDOUT)
        _write(ws, ".prism/heldout/t2/test_t2.py", T2_HELDOUT)
    return ws


def project(**overrides) -> ProjectConfig:
    values = {
        "worker_model": "worker-small",
        "escalate_model": "worker-big",
        "rounds": 2,
        "layer": "orchestrate",
    }
    values.update(overrides)
    return ProjectConfig(**values)


def two_task_plan() -> Plan:
    return Plan(
        title="Fix calculator",
        tasks=[
            PlanTask(
                id="t1",
                title="Fix add",
                goal="Make add return a + b",
                owns=["app/add.py"],
                do_not_touch=["tests/**"],
                depends_on=[],
            ),
            PlanTask(
                id="t2",
                title="Fix mul",
                goal="Make mul return a * b",
                owns=["app/mul.py"],
                do_not_touch=["tests/**"],
                depends_on=["t1"],
            ),
        ],
    )


def fixer(*, add: bool = False, mul: bool = False):
    def behavior(ws: Path, task, attempt: int, feedback):
        if add:
            _write(ws, "app/add.py", FIXED_ADD)
        if mul:
            _write(ws, "app/mul.py", FIXED_MUL)
        return None

    return behavior


def default_behaviors() -> dict:
    return {"t1": fixer(add=True), "t2": fixer(mul=True)}


class FakeRunner:
    """Stands in for SWEAgentSubtaskRunner; edits files instead of running SWE-agent."""

    def __init__(self, behaviors: dict | None = None, *, cost: float = 0.05, calls: int = 2, model: str = "fake-model"):
        self.behaviors = dict(behaviors or {})
        self.cost = cost
        self.calls = calls
        self.model = model
        self.records: list[dict] = []

    def run(self, task, *, workspace, feedback, attempt, role, model=""):
        self.records.append(
            {
                "id": task.id,
                "task": task,
                "feedback": feedback,
                "attempt": attempt,
                "role": role,
                "model": model,
            }
        )
        behavior = self.behaviors.get(task.id)
        error = None
        if behavior is not None:
            outcome = behavior(Path(workspace), task, attempt, feedback)
            if isinstance(outcome, str):
                error = outcome
        return SubtaskRunResult(
            cost_usd=self.cost,
            calls=self.calls,
            model=model or self.model,
            exit_status="submitted" if error is None else "error",
            error=error,
        )


PLAN_JSON = json.dumps(
    {
        "title": "Fix calculator",
        "tasks": [
            {
                "id": "t1",
                "title": "Fix add",
                "goal": "Make add return a + b",
                "owns": ["app/add.py"],
                "do_not_touch": ["tests/**"],
                "depends_on": [],
            },
            {
                "id": "t2",
                "title": "Fix mul",
                "goal": "Make mul return a * b",
                "owns": ["app/mul.py"],
                "do_not_touch": ["tests/**"],
                "depends_on": ["t1"],
            },
        ],
    }
)


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------
def test_plan_from_json_text_parses_fenced_json():
    plan = loop.plan_from_json_text("```json\n" + PLAN_JSON + "\n```")
    assert plan.title == "Fix calculator"
    assert [t.id for t in plan.tasks] == ["t1", "t2"]
    assert plan.tasks[0].owns == ["app/add.py"]
    assert plan.tasks[1].depends_on == ["t1"]
    assert plan.tasks[1].do_not_touch == ["tests/**"]


def test_plan_from_json_text_extracts_object_from_prose():
    plan = loop.plan_from_json_text("Here is the plan:\n" + PLAN_JSON + "\nHope this helps!")
    assert plan.title == "Fix calculator"
    assert len(plan.tasks) == 2


@pytest.mark.parametrize(
    "text",
    [
        "I cannot help with that",
        "{not valid json}",
        '{"tasks": "nope"}',
        '{"tasks": [{"title": "only title"}]}',
        '{"tasks": ["not an object"]}',
        (
            '{"title": "overlap", "tasks": ['
            '{"id": "t1", "title": "a", "goal": "a", "owns": ["app/**"]},'
            '{"id": "t2", "title": "b", "goal": "b", "owns": ["app/add.py"]}]}'
        ),
    ],
)
def test_plan_from_json_text_rejects_bad_plans(text: str):
    with pytest.raises(PlanError):
        loop.plan_from_json_text(text)


def test_single_task_plan_covers_whole_workspace():
    task = "Fix the failing calculator tests\nwith more detail on line two"
    plan = loop.single_task_plan(task)
    assert plan.title == "Fix the failing calculator tests"
    assert len(plan.tasks) == 1
    only = plan.tasks[0]
    assert only.id == "t1"
    assert only.owns == ["**"]
    assert only.do_not_touch == []
    assert only.depends_on == []
    assert only.goal == task


def test_single_task_plan_handles_blank_input():
    plan = loop.single_task_plan("   ")
    assert plan.title == "Untitled task"
    assert plan.tasks[0].goal == "Untitled task"


def test_generate_plan_calls_planner_writes_plan_and_records_node(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    prompts: list[str] = []

    def planner(task: str) -> PlannerResult:
        prompts.append(task)
        return PlannerResult(text="```json\n" + PLAN_JSON + "\n```", cost_usd=0.02, calls=1)

    plan = loop.generate_plan(ws, "make the calculator work", planner)

    assert prompts == ["make the calculator work"]
    assert plan.title == "Fix calculator"
    assert (ws / "PLAN.md").exists()
    loaded = load_plan(ws)
    assert plan_digest(loaded) == plan_digest(plan)
    nodes = read_nodes(ws)
    assert len(nodes) == 1
    assert nodes[0].status == "planned"
    assert nodes[0].reason == "planner: Fix calculator"
    assert nodes[0].cost_delta == 0.02
    assert nodes[0].calls_delta == 1
    assert nodes[0].receipt is None


def test_generate_plan_invalid_output_records_failed_node_and_writes_nothing(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    planner = lambda task: PlannerResult(text="no plan for you", cost_usd=0.01, calls=1)
    with pytest.raises(PlanError):
        loop.generate_plan(ws, "task", planner)
    assert not (ws / "PLAN.md").exists()
    nodes = read_nodes(ws)
    assert len(nodes) == 1
    assert nodes[0].status == "failed"
    assert nodes[0].cost_delta == 0.01
    assert nodes[0].calls_delta == 1
    assert "invalid plan" in nodes[0].reason


def test_generate_plan_can_skip_writing_plan_file(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    planner = lambda task: PlannerResult(text=PLAN_JSON, cost_usd=0.02, calls=1)
    plan = loop.generate_plan(ws, "task", planner, write=False)
    assert plan.title == "Fix calculator"
    assert not (ws / "PLAN.md").exists()
    assert len(read_nodes(ws)) == 1


def test_plan_markdown_renders_plan():
    text = loop.plan_markdown(two_task_plan())
    assert "# Plan: Fix calculator" in text
    assert "## t1. Fix add" in text
    assert "Depends on: t1" in text


# ---------------------------------------------------------------------------
# Orchestrate layer: happy path
# ---------------------------------------------------------------------------
def test_orchestrate_runs_tasks_in_dependency_order_with_gates(tmp_path: Path):
    ws = make_ws(tmp_path)
    write_plan_md(ws, two_task_plan())
    runner = FakeRunner(default_behaviors())
    logs: list[str] = []

    result = loop.run_plan(ws, runner, project=project(), log=logs.append)

    assert result.ok is True
    assert result.status == "done"
    assert result.plan.title == "Fix calculator"
    assert result.cost_usd == pytest.approx(0.10)
    assert result.calls == 4

    # t1 gate: root held-out + t1 held-out = 2; t2 gate: root + t2 = 2;
    # plan-final gate: root + t1 + t2 = 3.
    assert len(result.receipts) == 3
    for receipt in result.receipts:
        assert receipt.startswith("verified: tier 2")
        assert "worker=worker-small" in receipt
    assert "2 held-out" in result.receipts[0] and "$0.0500" in result.receipts[0]
    assert "2 held-out" in result.receipts[1]
    assert "3 held-out" in result.receipts[2] and "$0.1000" in result.receipts[2]

    state = load_state(ws)
    assert state["t1"] == "done" and state["t2"] == "done"

    nodes = read_nodes(ws)
    assert [(n.reason, n.status) for n in nodes] == [
        ("plan loaded", "planned"),
        ("t1 Fix add", "done"),
        ("t2 Fix mul", "done"),
        ("plan verification", "done"),
    ]
    assert nodes[0].receipt is None
    assert nodes[1].receipt == result.receipts[0]
    assert nodes[2].receipt == result.receipts[1]
    assert nodes[3].receipt == result.receipts[2]
    assert nodes[3].cost_delta == 0.0
    assert result.verification is not None and result.verification.passed
    assert result.verification.receipt == result.receipts[2]
    assert result.head == nodes[-1]

    assert [r["id"] for r in runner.records] == ["t1", "t2"]
    for record in runner.records:
        assert record["attempt"] == 0
        assert record["role"] == "worker"
        assert record["model"] == "worker-small"
        assert record["feedback"] is None
    assert runner.records[0]["task"].owns == ["app/add.py"]
    assert runner.records[1]["task"].owns == ["app/mul.py"]
    assert runner.records[1]["task"].depends_on == ["t1"]

    joined = "\n".join(logs)
    assert "[t1] attempt 1/2  (worker worker-small)" in joined
    assert "verified: tier 2" in joined
    assert (ws / "app/add.py").read_text(encoding="utf-8") == FIXED_ADD
    assert (ws / "app/mul.py").read_text(encoding="utf-8") == FIXED_MUL
    assert not (ws / "tests/_heldout").exists()


def test_orchestrate_orders_by_dependencies_not_plan_order(tmp_path: Path):
    ws = make_ws(tmp_path)
    original = two_task_plan()
    reordered = Plan(title="Out of order", tasks=[original.tasks[1], original.tasks[0]])
    write_plan_md(ws, reordered)
    runner = FakeRunner(default_behaviors())

    result = loop.run_plan(ws, runner, project=project())

    assert result.ok is True
    assert [r["id"] for r in runner.records] == ["t1", "t2"]


# ---------------------------------------------------------------------------
# Failure feedback, rounds, escalation
# ---------------------------------------------------------------------------
def test_heldout_failure_feeds_back_and_escalates_model(tmp_path: Path):
    ws = make_ws(tmp_path)
    write_plan_md(ws, two_task_plan())

    def partial_then_fix(ws_: Path, task, attempt: int, feedback):
        if attempt == 0:
            _write(ws_, "app/add.py", PARTIAL_ADD)
        else:
            _write(ws_, "app/add.py", FIXED_ADD)
        return None

    runner = FakeRunner({"t1": partial_then_fix, "t2": fixer(mul=True)})
    logs: list[str] = []

    result = loop.run_plan(ws, runner, project=project(rounds=2), log=logs.append)

    assert result.ok is True
    assert [r["id"] for r in runner.records] == ["t1", "t1", "t2"]
    first, retry, second = runner.records
    assert (first["attempt"], first["role"], first["model"]) == (0, "worker", "worker-small")
    assert first["feedback"] is None
    assert (retry["attempt"], retry["role"], retry["model"]) == (1, "escalate", "worker-big")
    assert retry["feedback"] is not None
    assert "held-out" in retry["feedback"]
    assert "test_add_negative" in retry["feedback"]
    assert (second["attempt"], second["role"], second["model"]) == (0, "worker", "worker-small")

    # 4 verifications: t1 attempt 1 (FAIL), t1 attempt 2 (pass), t2 (pass), final (pass).
    assert len(result.receipts) == 4
    assert result.receipts[0].startswith("FAIL")
    assert "tier 2" in result.receipts[0] and "held-out tests failed" in result.receipts[0]
    assert result.receipts[1].startswith("verified: tier 2")
    assert "worker=worker-big" in result.receipts[1]
    assert "$0.0500" in result.receipts[1]
    assert result.receipts[2].startswith("verified: tier 2")
    assert result.receipts[3].startswith("verified: tier 2") and "3 held-out" in result.receipts[3]

    assert result.cost_usd == pytest.approx(0.15)
    assert result.calls == 6
    nodes = read_nodes(ws)
    assert [(n.reason, n.status) for n in nodes] == [
        ("plan loaded", "planned"),
        ("t1 Fix add", "failed"),
        ("t1 Fix add (attempt 2)", "done"),
        ("t2 Fix mul", "done"),
        ("plan verification", "done"),
    ]
    assert result.head == nodes[-1]
    assert "(escalate worker-big)" in "\n".join(logs)


def test_visible_tier1_failure_feeds_back_then_escalates(tmp_path: Path):
    ws = make_ws(tmp_path)
    write_plan_md(ws, two_task_plan())

    def wrong_once_then_fix(ws_: Path, task, attempt: int, feedback):
        code = "def add(a, b):\n    return a + b + 1\n" if attempt == 0 else FIXED_ADD
        _write(ws_, "app/add.py", code)
        return None

    runner = FakeRunner({"t1": wrong_once_then_fix, "t2": fixer(mul=True)})
    result = loop.run_plan(ws, runner, project=project(rounds=2))

    assert result.ok is True
    assert len(result.receipts) == 4
    assert result.receipts[0].startswith("FAIL")
    assert "tier 1" in result.receipts[0] and "tests failed" in result.receipts[0]
    assert runner.records[1]["feedback"] is not None
    assert "FAIL" in runner.records[1]["feedback"]
    assert runner.records[1]["role"] == "escalate"


def test_escalation_rounds_exhausted_marks_task_failed(tmp_path: Path):
    ws = make_ws(tmp_path)
    write_plan_md(ws, two_task_plan())

    def always_partial(ws_: Path, task, attempt: int, feedback):
        _write(ws_, "app/add.py", PARTIAL_ADD)
        return None

    runner = FakeRunner({"t1": always_partial, "t2": fixer(mul=True)})
    logs: list[str] = []
    result = loop.run_plan(ws, runner, project=project(rounds=2), log=logs.append)

    assert result.ok is False
    assert result.status == "failed"
    assert [r["id"] for r in runner.records] == ["t1", "t1"]
    assert [r["role"] for r in runner.records] == ["worker", "escalate"]
    assert [r["model"] for r in runner.records] == ["worker-small", "worker-big"]
    assert runner.records[0]["feedback"] is None
    assert runner.records[1]["feedback"] is not None
    assert "held-out" in runner.records[1]["feedback"]
    assert "test_add_negative" in runner.records[1]["feedback"]
    assert len(result.receipts) == 2
    assert all(receipt.startswith("FAIL") and "tier 2" in receipt for receipt in result.receipts)
    assert result.cost_usd == pytest.approx(0.10)
    assert result.calls == 4
    state = load_state(ws)
    assert state["t1"] == "failed"
    assert state.get("t2", "pending") == "pending"
    nodes = read_nodes(ws)
    assert [(n.reason, n.status) for n in nodes] == [
        ("plan loaded", "planned"),
        ("t1 Fix add", "failed"),
        ("t1 Fix add (attempt 2)", "failed"),
    ]
    assert result.head == nodes[-1]
    assert result.verification is not None and result.verification.passed is False


# ---------------------------------------------------------------------------
# Runner errors
# ---------------------------------------------------------------------------
def test_runner_error_is_recorded_and_retried(tmp_path: Path):
    ws = make_ws(tmp_path)
    write_plan_md(ws, two_task_plan())

    def error_then_fix(ws_: Path, task, attempt: int, feedback):
        if attempt == 0:
            return "transient harness error"
        _write(ws_, "app/add.py", FIXED_ADD)
        return None

    runner = FakeRunner({"t1": error_then_fix, "t2": fixer(mul=True)})
    result = loop.run_plan(ws, runner, project=project(rounds=2))

    assert result.ok is True
    assert result.status == "done"
    assert [r["id"] for r in runner.records] == ["t1", "t1", "t2"]
    assert runner.records[1]["feedback"] == "transient harness error"
    assert runner.records[1]["role"] == "escalate"
    nodes = read_nodes(ws)
    assert [(n.reason, n.status) for n in nodes] == [
        ("plan loaded", "planned"),
        ("t1 Fix add: transient harness error", "runner_error"),
        ("t1 Fix add (attempt 2)", "done"),
        ("t2 Fix mul", "done"),
        ("plan verification", "done"),
    ]
    assert nodes[1].receipt is None
    assert nodes[1].cost_delta == 0.05 and nodes[1].calls_delta == 2
    assert len(result.receipts) == 3
    assert result.cost_usd == pytest.approx(0.15)
    assert result.calls == 6


def test_runner_error_exhausts_rounds_and_reports_runner_error(tmp_path: Path):
    ws = make_ws(tmp_path)
    write_plan_md(ws, two_task_plan())
    runner = FakeRunner({"t1": lambda ws_, task, attempt, feedback: "scratch repo unavailable"})

    result = loop.run_plan(ws, runner, project=project(rounds=1))

    assert result.ok is False
    assert result.status == "runner_error"
    assert result.verification is None
    assert result.receipts == []
    assert load_state(ws)["t1"] == "failed"
    assert [(n.reason, n.status) for n in read_nodes(ws)] == [
        ("plan loaded", "planned"),
        ("t1 Fix add: scratch repo unavailable", "runner_error"),
    ]
    assert result.cost_usd == pytest.approx(0.05)
    assert result.calls == 2


def test_runner_exception_is_caught_as_runner_error(tmp_path: Path):
    ws = make_ws(tmp_path)
    write_plan_md(ws, two_task_plan())

    def explode(ws_, task, attempt, feedback):
        raise RuntimeError("worker exploded")

    runner = FakeRunner({"t1": explode})
    result = loop.run_plan(ws, runner, project=project(rounds=1))

    assert result.ok is False
    assert result.status == "runner_error"
    assert result.verification is None
    nodes = read_nodes(ws)
    assert nodes[-1].status == "runner_error"
    assert "RuntimeError: worker exploded" in nodes[-1].reason
    # A runner that raised never reported stats, so no cost/calls are recorded.
    assert nodes[-1].cost_delta == 0.0 and nodes[-1].calls_delta == 0
    assert result.cost_usd == pytest.approx(0.0) and result.calls == 0
    assert load_state(ws)["t1"] == "failed"


# ---------------------------------------------------------------------------
# Plan-final gate
# ---------------------------------------------------------------------------
def test_final_gate_failure_fails_run_even_if_subtasks_passed(tmp_path: Path, monkeypatch):
    ws = make_ws(tmp_path)
    write_plan_md(ws, two_task_plan())
    real_verify = loop.verify
    verify_calls: list[dict] = []
    final_receipt = "FAIL \u00b7 tier 2 \u00b7 held-out tests failed (1 failed) \u00b7 worker=worker-small \u00b7 $0.1000"

    def fake_verify(workspace, proj, **kwargs):
        verify_calls.append(kwargs)
        if kwargs.get("final"):
            return Verification(
                tier=2,
                passed=False,
                oracle="heldout",
                summary="held-out tests failed (1 failed)",
                receipt=final_receipt,
                output="final gate output",
            )
        return real_verify(workspace, proj, **kwargs)

    monkeypatch.setattr(loop, "verify", fake_verify)
    runner = FakeRunner(default_behaviors())

    result = loop.run_plan(ws, runner, project=project())

    assert result.ok is False
    assert result.status == "failed"
    assert [c.get("task_id") for c in verify_calls[:2]] == ["t1", "t2"]
    assert verify_calls[2].get("final") is True
    assert load_state(ws) == {"t1": "done", "t2": "done"}
    assert len(result.receipts) == 3
    assert result.receipts[-1] == final_receipt
    assert result.verification is not None and result.verification.receipt == final_receipt
    nodes = read_nodes(ws)
    assert [(n.reason, n.status) for n in nodes] == [
        ("plan loaded", "planned"),
        ("t1 Fix add", "done"),
        ("t2 Fix mul", "done"),
        ("plan verification", "failed"),
    ]
    assert nodes[-1].receipt == final_receipt
    assert nodes[-1].cost_delta == 0.0 and nodes[-1].calls_delta == 0
    assert result.head == nodes[-1]


# ---------------------------------------------------------------------------
# Single layer
# ---------------------------------------------------------------------------
def test_single_layer_collapses_plan_into_one_run(tmp_path: Path):
    ws = make_ws(tmp_path)
    write_plan_md(ws, two_task_plan())
    runner = FakeRunner({"t1": fixer(add=True, mul=True)})
    logs: list[str] = []

    result = loop.run_plan(ws, runner, project=project(layer="single"), log=logs.append)

    assert result.ok is True
    assert result.status == "done"
    assert len(runner.records) == 1
    record = runner.records[0]
    assert record["task"].id == "t1"
    assert record["task"].owns == ["**"]
    assert record["task"].do_not_touch == []
    assert record["task"].depends_on == []
    assert "Plan: Fix calculator" in record["task"].goal
    assert "Make add return a + b" in record["task"].goal
    assert "Make mul return a * b" in record["task"].goal
    assert len(result.receipts) == 1
    assert result.receipts[0].startswith("verified: tier 2")
    assert "3 held-out" in result.receipts[0]
    assert "worker=worker-small" in result.receipts[0]
    assert load_state(ws) == {"t1": "done", "t2": "done"}
    assert [(n.reason, n.status) for n in read_nodes(ws)] == [
        ("plan loaded", "planned"),
        ("t1 Fix calculator", "done"),
    ]
    assert result.cost_usd == pytest.approx(0.05)
    assert result.calls == 2
    assert "[t1] attempt 1/2  (worker worker-small)" in "\n".join(logs)


def test_single_layer_without_heldout_reports_self_run_tier1(tmp_path: Path):
    ws = make_ws(tmp_path, heldout=False)
    write_plan_md(ws, two_task_plan())
    runner = FakeRunner({})  # broken code still passes the visible zero-tests

    result = loop.run_plan(ws, runner, project=project(layer="single", rounds=1))

    assert result.ok is True
    assert len(result.receipts) == 1
    assert result.receipts[0].startswith("tests: pass (self-run)")
    assert "tier 1" in result.receipts[0]
    assert "no independent verifier" in result.receipts[0]
    assert "verified" not in result.receipts[0]


def test_single_layer_failure_marks_every_task_failed(tmp_path: Path):
    ws = make_ws(tmp_path)
    write_plan_md(ws, two_task_plan())
    # Fix add only: the t2 held-out test is in scope for the single run and fails.
    runner = FakeRunner({"t1": fixer(add=True, mul=False)})

    result = loop.run_plan(ws, runner, project=project(layer="single", rounds=1))

    assert result.ok is False
    assert result.status == "failed"
    assert len(runner.records) == 1
    assert len(result.receipts) == 1
    assert result.receipts[0].startswith("FAIL")
    assert "tier 2" in result.receipts[0] and "held-out tests failed" in result.receipts[0]
    assert load_state(ws) == {"t1": "failed", "t2": "failed"}
    nodes = read_nodes(ws)
    assert [(n.reason, n.status) for n in nodes] == [
        ("plan loaded", "planned"),
        ("t1 Fix calculator", "failed"),
    ]


# ---------------------------------------------------------------------------
# Resume / persisted state / project config
# ---------------------------------------------------------------------------
def test_resume_skips_done_tasks(tmp_path: Path):
    ws = make_ws(tmp_path)
    write_plan_md(ws, two_task_plan())
    _write(ws, "app/add.py", FIXED_ADD)  # work from an earlier run
    set_task_status(ws, "t1", "done")
    runner = FakeRunner({"t2": fixer(mul=True)})

    result = loop.run_plan(ws, runner, project=project())

    assert result.ok is True
    assert [r["id"] for r in runner.records] == ["t2"]
    assert len(result.receipts) == 2
    assert "2 held-out" in result.receipts[0]
    assert "3 held-out" in result.receipts[1]
    assert load_state(ws) == {"t1": "done", "t2": "done"}
    assert [n.reason for n in read_nodes(ws)] == ["plan loaded", "t2 Fix mul", "plan verification"]


def test_failed_state_blocks_rerun_without_runner_calls(tmp_path: Path):
    ws = make_ws(tmp_path)
    write_plan_md(ws, two_task_plan())
    set_task_status(ws, "t1", "failed")
    runner = FakeRunner(default_behaviors())

    result = loop.run_plan(ws, runner, project=project())

    assert result.ok is False
    assert result.status == "failed"
    assert runner.records == []
    assert result.receipts == []
    assert result.verification is None
    assert load_state(ws)["t1"] == "failed"
    assert [(n.reason, n.status) for n in read_nodes(ws)] == [("plan loaded", "planned")]


def test_all_tasks_done_runs_only_plan_final_gate(tmp_path: Path):
    ws = make_ws(tmp_path)
    write_plan_md(ws, two_task_plan())
    _write(ws, "app/add.py", FIXED_ADD)
    _write(ws, "app/mul.py", FIXED_MUL)
    set_task_status(ws, "t1", "done")
    set_task_status(ws, "t2", "done")
    runner = FakeRunner({})

    result = loop.run_plan(ws, runner, project=project())

    assert result.ok is True
    assert result.status == "done"
    assert runner.records == []
    assert len(result.receipts) == 1
    assert result.receipts[0].startswith("verified: tier 2") and "3 held-out" in result.receipts[0]
    assert [(n.reason, n.status) for n in read_nodes(ws)] == [
        ("plan loaded", "planned"),
        ("plan verification", "done"),
    ]


def test_invalid_layer_and_rounds_raise_before_loading_plan(tmp_path: Path):
    ws = tmp_path / "empty"
    ws.mkdir()
    runner = FakeRunner({})
    with pytest.raises(ValueError):
        loop.run_plan(ws, runner, project=project(layer="bogus"))
    with pytest.raises(ValueError):
        loop.run_plan(ws, runner, project=project(rounds=0))


def test_project_config_is_loaded_from_workspace(tmp_path: Path):
    ws = make_ws(tmp_path)
    write_plan_md(ws, two_task_plan())
    save_project_config(
        ws,
        ProjectConfig(layer="single", rounds=1, worker_model="cfg-worker", escalate_model="cfg-big"),
    )
    runner = FakeRunner({"t1": fixer(add=True, mul=True)})

    result = loop.run_plan(ws, runner)

    assert result.ok is True
    assert len(runner.records) == 1
    assert runner.records[0]["model"] == "cfg-worker"
    assert result.receipts[0].startswith("verified: tier 2")


def test_run_with_planner_generated_plan_end_to_end(tmp_path: Path):
    ws = make_ws(tmp_path)

    def planner(task: str) -> PlannerResult:
        return PlannerResult(text=PLAN_JSON, cost_usd=0.02, calls=1)

    plan = loop.generate_plan(ws, "fix the calculator", planner)
    runner = FakeRunner(default_behaviors())

    result = loop.run_plan(ws, runner, project=project(worker_model="worker-plan"))

    assert plan.title == result.plan.title
    assert result.ok is True
    assert result.cost_usd == pytest.approx(0.12)  # planner 0.02 + two attempts
    assert result.calls == 5  # planner 1 + two attempts * 2
    reasons = [n.reason for n in read_nodes(ws)]
    assert reasons[0] == "planner: Fix calculator"
    assert "plan verification" not in reasons or reasons[-1] == "plan verification"
    assert reasons[0] != "plan loaded"  # timeline already existed from the planner
    assert all(r["model"] == "worker-plan" for r in runner.records)
