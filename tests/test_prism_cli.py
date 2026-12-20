"""CLI tests for ``sweagent prism``.

Runner construction is faked so no SWE-agent environment, Docker or model is
started; plan/verify gates still run real pytest on tiny tmp workspaces.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from sweagent.prism import cli
from sweagent.prism.models import PlannerResult, SubtaskRunResult
from sweagent.prism.plan import load_plan, load_state, plan_digest, set_task_status, write_plan_md
from sweagent.prism.timeline import append_node, read_nodes

BROKEN_ADD = "def add(a, b):\n    return a - b\n"
FIXED_ADD = "def add(a, b):\n    return a + b\n"
BROKEN_MUL = "def mul(a, b):\n    return a + b\n"
FIXED_MUL = "def mul(a, b):\n    return a * b\n"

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
GLOBAL_HELDOUT = "from app.add import add\n\n\ndef test_add_positive():\n    assert add(2, 3) == 5\n"
T1_HELDOUT = "from app.add import add\n\n\ndef test_add_negative():\n    assert add(-1, -2) == -3\n"
T2_HELDOUT = "from app.mul import mul\n\n\ndef test_mul_positive():\n    assert mul(2, 3) == 6\n"

TWO_TASK_PLAN_JSON = json.dumps(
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


def _write(ws: Path, rel: str, text: str) -> None:
    path = ws / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def make_ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    _write(ws, "conftest.py", CONFTEST)
    _write(ws, "app/__init__.py", "")
    _write(ws, "app/add.py", BROKEN_ADD)
    _write(ws, "app/mul.py", BROKEN_MUL)
    _write(ws, "tests/test_visible.py", VISIBLE_TESTS)
    _write(ws, ".prism/heldout/test_global.py", GLOBAL_HELDOUT)
    _write(ws, ".prism/heldout/t1/test_t1.py", T1_HELDOUT)
    _write(ws, ".prism/heldout/t2/test_t2.py", T2_HELDOUT)
    return ws


def fixer(*, add: bool = False, mul: bool = False):
    def behavior(ws: Path, task, attempt: int, feedback):
        if add:
            _write(ws, "app/add.py", FIXED_ADD)
        if mul:
            _write(ws, "app/mul.py", FIXED_MUL)
        return None

    return behavior


def two_task_plan():
    from sweagent.prism.models import Plan, PlanTask

    return Plan(
        title="Fix calculator",
        tasks=[
            PlanTask(id="t1", title="Fix add", goal="Make add return a + b", owns=["app/add.py"], depends_on=[]),
            PlanTask(id="t2", title="Fix mul", goal="Make mul return a * b", owns=["app/mul.py"], depends_on=["t1"]),
        ],
    )


def install_fake_runner(monkeypatch, behaviors: dict, *, cost: float = 0.05, calls: int = 2):
    """Replace the SWE-agent runner class with a file-editing fake."""
    state: dict = {"instances": []}

    class FakeRunner:
        def __init__(self, config):
            self.config = config
            self.records: list[dict] = []
            state["instances"].append(self)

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
            behavior = behaviors.get(task.id)
            error = None
            if behavior is not None:
                outcome = behavior(Path(workspace), task, attempt, feedback)
                if isinstance(outcome, str):
                    error = outcome
            return SubtaskRunResult(
                cost_usd=cost,
                calls=calls,
                model=model or "fake-model",
                exit_status="submitted" if error is None else "error",
                error=error,
            )

    monkeypatch.setattr(cli, "SWEAgentSubtaskRunner", FakeRunner)
    return state


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------
def test_plan_single_writes_plan_without_swe_config(tmp_path: Path, capsys):
    ws = tmp_path / "ws"
    ws.mkdir()

    rc = cli.main(["plan", "--workspace", str(ws), "--task", "fix", "the", "bug", "--single"])
    out = capsys.readouterr().out

    assert rc == 0
    assert "# Plan: fix the bug" in out
    assert "wrote PLAN.md" in out
    assert "nothing executed" in out
    plan = load_plan(ws)
    assert plan.title == "fix the bug"
    assert plan.tasks[0].goal == "fix the bug"
    assert plan.tasks[0].owns == ["**"]
    assert read_nodes(ws) == []

    rc = cli.main(["plan", "--workspace", str(ws), "--task", "other", "--single"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "already exists" in captured.err
    assert load_plan(ws).title == "fix the bug"

    rc = cli.main(["plan", "--workspace", str(ws), "--task", "other", "--single", "--force"])
    assert rc == 0
    capsys.readouterr()
    assert load_plan(ws).title == "other"


def test_plan_forwards_swe_args_to_config_and_planner(tmp_path: Path, monkeypatch, capsys):
    ws = tmp_path / "ws"
    ws.mkdir()
    captured: dict = {}

    def fake_build(config_files, extra_args):
        captured["files"] = config_files
        captured["extra"] = extra_args
        return "CONFIG"

    def fake_planner_from_config(config, planner_model=None):
        captured["config"] = config
        captured["planner_model"] = planner_model

        def planner(task: str) -> PlannerResult:
            captured["task"] = task
            return PlannerResult(text=TWO_TASK_PLAN_JSON, cost_usd=0.02, calls=1)

        return planner

    monkeypatch.setattr(cli, "build_run_config", fake_build)
    monkeypatch.setattr(cli, "planner_from_config", fake_planner_from_config)

    rc = cli.main(
        [
            "plan",
            "--workspace",
            str(ws),
            "--task",
            "fix",
            "calculator",
            "--swe-config",
            "cfg.yaml",
            "--planner-model",
            "planner-x",
            "--agent.model.name",
            "openai/gpt-4o",
        ]
    )
    out = capsys.readouterr().out

    assert rc == 0
    assert captured["files"] == [Path("cfg.yaml")]
    assert captured["extra"] == ["--agent.model.name", "openai/gpt-4o"]
    assert captured["config"] == "CONFIG"
    assert captured["planner_model"] == "planner-x"
    assert captured["task"] == "fix calculator"
    assert (ws / "PLAN.md").exists()
    assert load_plan(ws).title == "Fix calculator"
    nodes = read_nodes(ws)
    assert len(nodes) == 1
    assert nodes[0].reason == "planner: Fix calculator"
    assert nodes[0].cost_delta == 0.02 and nodes[0].calls_delta == 1
    assert "wrote PLAN.md" in out and "nothing executed" in out


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def test_run_without_plan_errors_before_building_config(tmp_path: Path, monkeypatch, capsys):
    ws = tmp_path / "ws"
    ws.mkdir()

    def fail_build(*args, **kwargs):
        raise AssertionError("build_run_config must not be called without a plan")

    monkeypatch.setattr(cli, "build_run_config", fail_build)
    rc = cli.main(["run", "--workspace", str(ws), "--swe-config", "cfg.yaml"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "no PLAN.md" in captured.err


def test_run_task_in_single_layer(tmp_path: Path, monkeypatch, capsys):
    ws = make_ws(tmp_path)
    captured: dict = {}

    def fake_build(config_files, extra_args):
        captured["files"] = config_files
        captured["extra"] = extra_args
        return "CONFIG"

    monkeypatch.setattr(cli, "build_run_config", fake_build)
    state = install_fake_runner(monkeypatch, {"t1": fixer(add=True, mul=True)})

    rc = cli.main(
        [
            "run",
            "--workspace",
            str(ws),
            "--task",
            "fix",
            "calculator",
            "--layer",
            "single",
            "--rounds",
            "1",
            "--swe-config",
            "cfg.yaml",
            "--agent.model.name",
            "m",
        ]
    )
    out = capsys.readouterr().out

    assert rc == 0
    assert captured["files"] == [Path("cfg.yaml")]
    assert captured["extra"] == ["--agent.model.name", "m"]
    assert state["instances"][0].config == "CONFIG"
    assert "layer=single" in out
    assert "== done" in out
    assert "verified: tier 2" in out and "3 held-out" in out
    assert "2 nodes" in out
    assert len(state["instances"]) == 1
    records = state["instances"][0].records
    assert [r["id"] for r in records] == ["t1"]
    assert records[0]["task"].owns == ["**"]
    assert records[0]["task"].goal.startswith("Plan: fix calculator")
    assert load_plan(ws).title == "fix calculator"
    assert load_state(ws) == {"t1": "done"}
    assert (ws / "app/add.py").read_text(encoding="utf-8") == FIXED_ADD
    assert (ws / "app/mul.py").read_text(encoding="utf-8") == FIXED_MUL

    # --task refuses to overwrite PLAN.md without --force
    rc = cli.main(["run", "--workspace", str(ws), "--task", "other", "--layer", "single"])
    captured_err = capsys.readouterr()
    assert rc == 1
    assert "already exists" in captured_err.err


def test_run_single_layer_failure_returns_nonzero(tmp_path: Path, monkeypatch, capsys):
    ws = make_ws(tmp_path)
    monkeypatch.setattr(cli, "build_run_config", lambda files, extra: "CONFIG")
    install_fake_runner(monkeypatch, {"t1": fixer(add=True, mul=False)})

    assert cli.main(["plan", "--workspace", str(ws), "--task", "fix it", "--single"]) == 0
    capsys.readouterr()

    rc = cli.main(["run", "--workspace", str(ws), "--layer", "single", "--rounds", "1", "--swe-config", "cfg.yaml"])
    out = capsys.readouterr().out

    assert rc == 1
    assert "== failed" in out
    assert "FAIL" in out and "tier 2" in out
    assert load_state(ws) == {"t1": "failed"}


def test_run_task_orchestrate_uses_planner_then_saved_plan(tmp_path: Path, monkeypatch, capsys):
    ws = make_ws(tmp_path)
    captured: dict = {}

    def fake_build(config_files, extra_args):
        captured["files"] = config_files
        captured["extra"] = extra_args
        return "CONFIG"

    def fake_planner_from_config(config, planner_model=None):
        captured["planner_config"] = config

        def planner(task: str) -> PlannerResult:
            captured["task"] = task
            return PlannerResult(text=TWO_TASK_PLAN_JSON, cost_usd=0.02, calls=1)

        return planner

    monkeypatch.setattr(cli, "build_run_config", fake_build)
    monkeypatch.setattr(cli, "planner_from_config", fake_planner_from_config)
    fake_build_count = {"n": 0}

    def counting_build(config_files, extra_args):
        fake_build_count["n"] += 1
        return fake_build(config_files, extra_args)

    monkeypatch.setattr(cli, "build_run_config", counting_build)
    state = install_fake_runner(monkeypatch, {"t1": fixer(add=True), "t2": fixer(mul=True)})

    rc = cli.main(
        [
            "run",
            "--workspace",
            str(ws),
            "--task",
            "fix",
            "calculator",
            "--layer",
            "orchestrate",
            "--swe-config",
            "cfg.yaml",
        ]
    )
    out = capsys.readouterr().out

    assert rc == 0
    assert captured["planner_config"] == "CONFIG"
    assert captured["task"] == "fix calculator"
    assert "layer=orchestrate" in out
    assert "== done" in out
    assert "verified: tier 2" in out and "3 held-out" in out
    assert "$0.1200" in out and "5 calls" in out and "4 nodes" in out
    assert [r["id"] for r in state["instances"][0].records] == ["t1", "t2"]
    assert load_state(ws) == {"t1": "done", "t2": "done"}
    assert [n.reason for n in read_nodes(ws)] == [
        "planner: Fix calculator",
        "t1 Fix add",
        "t2 Fix mul",
        "plan verification",
    ]

    # Second run uses the saved PLAN.md and only needs the plan-final gate.
    rc = cli.main(["run", "--workspace", str(ws), "--swe-config", "cfg.yaml"])
    out = capsys.readouterr().out

    assert rc == 0
    assert "== done" in out
    assert len(state["instances"]) == 2
    assert state["instances"][1].records == []
    assert fake_build_count["n"] == 2
    assert len(read_nodes(ws)) == 5
    assert read_nodes(ws)[-1].reason == "plan verification"


# ---------------------------------------------------------------------------
# status / timeline
# ---------------------------------------------------------------------------
def test_status_json_and_human(tmp_path: Path, capsys):
    ws = tmp_path / "ws"
    ws.mkdir()

    assert cli.main(["status", "--workspace", str(ws), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["workspace"] == str(ws.resolve())
    assert payload["plan"] is None
    assert payload["head"] is None
    assert payload["cost_usd"] == 0.0 and payload["calls"] == 0 and payload["nodes"] == 0

    assert cli.main(["status", "--workspace", str(ws)]) == 0
    out = capsys.readouterr().out
    assert "plan:      none" in out
    assert "head:      none" in out
    assert "$0.0000" in out

    plan = two_task_plan()
    write_plan_md(ws, plan)
    set_task_status(ws, "t1", "done")
    set_task_status(ws, "t2", "in_progress")
    append_node(ws, reason="t1 Fix add", status="done", receipt="verified: tier 2", cost_delta=0.05, calls_delta=2)
    append_node(ws, reason="t2 Fix mul", status="failed", receipt="FAIL \u00b7 tier 2", cost_delta=0.05, calls_delta=3)

    assert cli.main(["status", "--workspace", str(ws), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["plan"]["title"] == "Fix calculator"
    assert payload["plan"]["digest"] == plan_digest(plan)
    tasks = payload["plan"]["tasks"]
    assert [t["id"] for t in tasks] == ["t1", "t2"]
    assert [t["status"] for t in tasks] == ["done", "in_progress"]
    assert tasks[0]["owns"] == ["app/add.py"]
    assert tasks[1]["depends_on"] == ["t1"]
    assert tasks[0]["goal"] == "Make add return a + b"
    assert payload["cost_usd"] == 0.1
    assert payload["calls"] == 5
    assert payload["nodes"] == 2
    assert payload["head"]["id"] == "n2" and payload["head"]["status"] == "failed"
    assert payload["head"]["reason"] == "t2 Fix mul"
    assert payload["head"]["receipt"].startswith("FAIL")

    assert cli.main(["status", "--workspace", str(ws)]) == 0
    out = capsys.readouterr().out
    assert "Fix calculator" in out
    assert "t1   done" in out and "t2   in_progress" in out
    assert "<- t1" in out
    assert "head:      n2 [failed]" in out
    assert "$0.1000" in out and "5 calls" in out and "2 nodes" in out


def test_timeline_json_and_human(tmp_path: Path, capsys):
    ws = tmp_path / "ws"
    ws.mkdir()

    assert cli.main(["timeline", "--workspace", str(ws), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == []
    assert cli.main(["timeline", "--workspace", str(ws)]) == 0
    assert "no timeline yet" in capsys.readouterr().out

    append_node(ws, reason="plan loaded", status="planned")
    append_node(ws, reason="t1 Fix add", status="done", receipt="verified: tier 2", cost_delta=0.05, calls_delta=2)

    assert cli.main(["timeline", "--workspace", str(ws), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert [d["id"] for d in data] == ["n1", "n2"]
    assert [d["status"] for d in data] == ["planned", "done"]
    assert data[1]["receipt"] == "verified: tier 2"
    assert data[1]["cost_delta"] == 0.05 and data[1]["calls_delta"] == 2
    assert set(data[1]) == {"id", "ts", "reason", "status", "receipt", "cost_delta", "calls_delta"}

    assert cli.main(["timeline", "--workspace", str(ws)]) == 0
    out = capsys.readouterr().out
    assert "n1" in out and "plan loaded" in out
    assert "n2" in out and "t1 Fix add" in out
    assert "$0.0500" in out and "2 calls" in out
    assert "verified: tier 2" in out


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------
def test_verify_command_pass_and_fail(tmp_path: Path, capsys):
    ws = make_ws(tmp_path)
    _write(ws, "app/add.py", FIXED_ADD)
    _write(ws, "app/mul.py", FIXED_MUL)

    rc = cli.main(["verify", "--workspace", str(ws), "--final", "--worker-model", "tester"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "verified: tier 2" in out
    assert "3 held-out" in out and "worker=tester" in out
    assert "passed=True" in out and "oracle=heldout" in out and "tier=2" in out

    _write(ws, "app/add.py", BROKEN_ADD)
    rc = cli.main(["verify", "--workspace", str(ws), "--final"])
    out = capsys.readouterr().out
    assert rc == 1
    assert out.startswith("FAIL")
    assert "tier 2" in out and "held-out tests failed" in out
    assert "passed=False" in out


# ---------------------------------------------------------------------------
# registration in sweagent
# ---------------------------------------------------------------------------
def test_prism_registered_in_sweagent_cli(tmp_path: Path, capsys):
    from sweagent.run import run as run_mod

    parsed, remaining = run_mod.get_cli().parse_known_args(
        ["prism", "status", "--workspace", str(tmp_path), "--json"]
    )
    assert parsed.command == "prism"
    assert remaining == ["status", "--workspace", str(tmp_path), "--json"]

    with pytest.raises(SystemExit) as exc:
        run_mod.main(["prism", "--help"])
    assert exc.value.code == 0
    help_out = capsys.readouterr().out
    assert "sweagent prism" in help_out
    assert "plan,run,status,timeline,verify" in help_out

    with pytest.raises(SystemExit) as exc:
        run_mod.main(["prism", "status", "--workspace", str(tmp_path), "--json"])
    assert exc.value.code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["plan"] is None and payload["nodes"] == 0
