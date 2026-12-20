"""Tests for PLAN.md parsing, rendering, validation, digests and state."""
from __future__ import annotations

import json

import pytest

from sweagent.prism.models import Plan, PlanTask
from sweagent.prism.plan import (
    PLAN_FILENAME,
    STATE_REL,
    VALID_STATUSES,
    PlanError,
    globs_overlap,
    load_plan,
    load_state,
    match_glob,
    parse_plan_text,
    plan_digest,
    ready_tasks,
    render_plan_md,
    save_state,
    set_task_status,
    task_status,
    validate_plan,
    write_plan_md,
)

SAMPLE = """\
# Plan: Add expense features

## t1. Implement formatINR — owned: src/expenses.py, `src/format.py`
Goal: Format numbers with Indian digit grouping.
Depends on: none
Do not touch: tests/**

## t2. Implement parseINR — owned: src/parse.py
Goal: Parse a rupee string.
"""


def sample_plan() -> Plan:
    return Plan(
        title="Add expense features",
        tasks=[
            PlanTask(
                id="t1",
                title="Implement formatINR",
                goal="Format numbers with Indian digit grouping.",
                owns=["src/expenses.py", "src/format.py"],
                do_not_touch=["tests/**"],
            ),
            PlanTask(
                id="t2",
                title="Implement parseINR",
                goal="Parse a rupee string.",
                owns=["src/parse.py"],
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Parsing / rendering
# ---------------------------------------------------------------------------


def test_parse_sample():
    plan = parse_plan_text(SAMPLE)
    assert plan == sample_plan()
    assert plan.source_path == "PLAN.md"


def test_roundtrip_parse_render_parse():
    once = parse_plan_text(SAMPLE)
    rendered = render_plan_md(once)
    twice = parse_plan_text(rendered)
    assert twice == once
    assert render_plan_md(twice) == rendered


def test_render_canonical_format():
    rendered = render_plan_md(sample_plan())
    assert rendered.startswith("# Plan: Add expense features\n\n## t1.")
    assert (
        "## t1. Implement formatINR — owned: src/expenses.py, src/format.py\n"
        in rendered
    )
    assert "Depends on: none\n" in rendered
    assert "Do not touch: tests/**\n" in rendered
    assert rendered.endswith(
        "Goal: Parse a rupee string.\nDepends on: none\nDo not touch:\n"
    )
    assert not rendered.endswith("\n\n")


def test_goal_continuation_joins_with_spaces():
    text = """\
# Plan: Continuation
## t1. Task — owned: a.py
Goal: first line
second line
third line
Depends on: none
"""
    task = parse_plan_text(text).tasks[0]
    assert task.goal == "first line second line third line"


def test_title_is_case_insensitive():
    plan = parse_plan_text("# plan: lowercase title\n")
    assert plan.title == "lowercase title"
    assert plan.tasks == []


@pytest.mark.parametrize(
    "text, expected_line",
    [
        ("", 1),
        ("not a plan\n", 1),
        ("# Plan: X\n\nstray content\n", 3),
        ("# Plan: X\n## t1 A — owned: a.py\nGoal: g\n", 2),
        ("# Plan: X\n## . A — owned: a.py\nGoal: g\n", 2),
        ("# Plan: X\n## t1. A\nGoal: g\n", 2),
        ("# Plan: X\n## t1. A — owned: \nGoal: g\n", 2),
        ("# Plan: X\n## t1. A — owned: a.py\n", 2),
        ("# Plan: X\n## t1. A — owned: a.py\nGoal:\n", 2),
        ("# Plan: X\n## t1. A — owned: a.py\nGoal: g\nNotes: n\n", 4),
        ("# Plan: X\n## t1. A — owned: a.py\nGoal: g\nGoal: h\n", 4),
        (
            "# Plan: X\n## t1. A — owned: a.py\nGoal: g\n"
            "Do not touch: x\nDo not touch: y\n",
            5,
        ),
    ],
)
def test_parse_errors_carry_line_numbers(text, expected_line):
    with pytest.raises(PlanError) as excinfo:
        parse_plan_text(text)
    assert excinfo.value.line == expected_line


def test_parse_accepts_dash_variants_and_backticks():
    for separator in ("—", "–", "--"):
        text = f"# Plan: X\n## t1. A {separator} owned: `a.py`, b.py\nGoal: g\n"
        task = parse_plan_text(text).tasks[0]
        assert task.owns == ["a.py", "b.py"]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_valid_plan_has_no_errors():
    assert validate_plan(sample_plan()) == []


@pytest.mark.parametrize(
    "plan, needle",
    [
        (Plan(title="Empty", tasks=[]), "no tasks"),
        (
            Plan(
                title="Dup",
                tasks=[
                    PlanTask(id="t1", title="A", goal="g", owns=["a.py"]),
                    PlanTask(id="t1", title="B", goal="g", owns=["b.py"]),
                ],
            ),
            "duplicate task id",
        ),
        (
            Plan(
                title="Bad id",
                tasks=[PlanTask(id="1bad", title="A", goal="g", owns=["a.py"])],
            ),
            "invalid task id",
        ),
        (
            Plan(
                title="Unknown dep",
                tasks=[
                    PlanTask(
                        id="t1",
                        title="A",
                        goal="g",
                        owns=["a.py"],
                        depends_on=["nope"],
                    )
                ],
            ),
            "unknown task",
        ),
        (
            Plan(
                title="Self dep",
                tasks=[
                    PlanTask(
                        id="t1",
                        title="A",
                        goal="g",
                        owns=["a.py"],
                        depends_on=["t1"],
                    )
                ],
            ),
            "depends on itself",
        ),
        (
            Plan(
                title="No owns",
                tasks=[PlanTask(id="t1", title="A", goal="g", owns=[])],
            ),
            "no owned globs",
        ),
        (
            Plan(
                title="Overlap",
                tasks=[
                    PlanTask(id="t1", title="A", goal="g", owns=["src/*.py"]),
                    PlanTask(id="t2", title="B", goal="g", owns=["src/a.py"]),
                ],
            ),
            "overlapping globs",
        ),
    ],
)
def test_validation_errors(plan, needle):
    errors = validate_plan(plan)
    assert errors
    assert any(needle in error for error in errors)


def test_cycle_error_names_cycle_ids():
    plan = Plan(
        title="Cycle",
        tasks=[
            PlanTask(
                id="a", title="A", goal="g", owns=["a.py"], depends_on=["b"]
            ),
            PlanTask(
                id="b", title="B", goal="g", owns=["b.py"], depends_on=["a"]
            ),
        ],
    )
    errors = validate_plan(plan)
    cycle_errors = [error for error in errors if "cycle" in error]
    assert cycle_errors
    message = cycle_errors[0]
    assert "a" in message and "b" in message
    assert "->" in message


# ---------------------------------------------------------------------------
# Digest
# ---------------------------------------------------------------------------


def test_digest_is_stable_and_changes_on_edit():
    plan = sample_plan()
    digest = plan_digest(plan)
    assert len(digest) == 12
    assert all(char in "0123456789abcdef" for char in digest)
    assert plan_digest(sample_plan()) == digest

    edited = sample_plan()
    edited.tasks[0].goal = "Something else entirely."
    assert plan_digest(edited) != digest


# ---------------------------------------------------------------------------
# Workspace I/O
# ---------------------------------------------------------------------------


def test_load_plan_from_disk(tmp_path):
    (tmp_path / PLAN_FILENAME).write_text(SAMPLE, encoding="utf-8")
    plan = load_plan(tmp_path)
    assert plan == sample_plan()
    assert plan.source_path.endswith(PLAN_FILENAME)


def test_load_plan_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_plan(tmp_path)


def test_load_plan_rejects_invalid_plan(tmp_path):
    (tmp_path / PLAN_FILENAME).write_text(
        "# Plan: Bad\n"
        "## t1. A — owned: a.py\nGoal: g\n"
        "## t1. B — owned: b.py\nGoal: g\n",
        encoding="utf-8",
    )
    with pytest.raises(PlanError, match="duplicate task id"):
        load_plan(tmp_path)


def test_write_plan_md_roundtrips(tmp_path):
    path = write_plan_md(tmp_path, sample_plan())
    assert path == tmp_path / PLAN_FILENAME
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    assert raw.endswith(b"\n")
    assert path.read_text(encoding="utf-8") == render_plan_md(sample_plan())
    assert load_plan(tmp_path) == sample_plan()


def test_write_plan_md_rejects_invalid_plan(tmp_path):
    bad = Plan(
        title="Bad",
        tasks=[
            PlanTask(id="t1", title="A", goal="g", owns=["a.py"]),
            PlanTask(id="t1", title="B", goal="g", owns=["b.py"]),
        ],
    )
    with pytest.raises(PlanError):
        write_plan_md(tmp_path, bad)
    assert not (tmp_path / PLAN_FILENAME).exists()


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


def test_state_save_load_and_sorting(tmp_path):
    save_state(tmp_path, {"t2": "done", "t1": "pending"})
    path = tmp_path / STATE_REL
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert text.index('"t1"') < text.index('"t2"')
    assert json.loads(text) == {"t1": "pending", "t2": "done"}
    assert load_state(tmp_path) == {"t1": "pending", "t2": "done"}


def test_state_missing_defaults_to_empty(tmp_path):
    assert load_state(tmp_path) == {}
    assert task_status(tmp_path, "t1") == "pending"
    assert not (tmp_path / STATE_REL).exists()


@pytest.mark.parametrize(
    "payload",
    [
        "not json at all",
        "[]",
        '{"t1": "bogus"}',
        '{"t1": 3}',
    ],
)
def test_state_malformed_raises(tmp_path, payload):
    path = tmp_path / STATE_REL
    path.parent.mkdir(parents=True)
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(PlanError):
        load_state(tmp_path)


def test_set_task_status_roundtrip(tmp_path):
    set_task_status(tmp_path, "t1", "in_progress")
    assert task_status(tmp_path, "t1") == "in_progress"
    set_task_status(tmp_path, "t1", "done")
    assert task_status(tmp_path, "t1") == "done"
    assert load_state(tmp_path) == {"t1": "done"}


def test_set_task_status_rejects_bad_status(tmp_path):
    with pytest.raises(PlanError):
        set_task_status(tmp_path, "t1", "finished")
    assert not (tmp_path / STATE_REL).exists()
    assert "pending" in VALID_STATUSES


# ---------------------------------------------------------------------------
# Ready tasks
# ---------------------------------------------------------------------------

DEP_PLAN = """\
# Plan: Dependencies
## t1. A — owned: a.py
Goal: a
## t2. B — owned: b.py
Goal: b
Depends on: t1
## t3. C — owned: c.py
Goal: c
Depends on: t1
## t4. D — owned: d.py
Goal: d
Depends on: t2, t3
"""


def test_ready_tasks_order_and_gating():
    plan = parse_plan_text(DEP_PLAN)
    ids = lambda tasks: [task.id for task in tasks]

    assert ids(ready_tasks(plan, {})) == ["t1"]
    assert ids(ready_tasks(plan, {"t1": "done"})) == ["t2", "t3"]
    assert ids(ready_tasks(plan, {"t1": "in_progress"})) == []
    assert ids(ready_tasks(plan, {"t1": "done", "t2": "done"})) == ["t3"]
    assert ids(
        ready_tasks(plan, {"t1": "done", "t2": "done", "t3": "done"})
    ) == ["t4"]
    assert ids(ready_tasks(plan, {"t1": "done", "t2": "failed"})) == ["t3"]
    assert ids(
        ready_tasks(
            plan,
            {"t1": "done", "t2": "done", "t3": "done", "t4": "done"},
        )
    ) == []


# ---------------------------------------------------------------------------
# Globs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path, pattern, expected",
    [
        ("src/a.py", "src/a.py", True),
        ("src/a.py", "src/b.py", False),
        ("src/a.py", "src/*.py", True),
        ("src/deep/a.py", "src/*.py", False),
        ("src/deep/a.py", "src/**", True),
        ("src/a.py", "src/**", True),
        ("a.py", "**/*.py", True),
        ("src/a.py", "**/*.py", True),
        ("src/a.md", "src/*.py", False),
        ("a.py", "?.py", True),
        ("ab.py", "?.py", False),
        ("src\\a.py", "src/a.py", True),
        ("./src/a.py", "src/*.py", True),
        ("x/src/a.py", "src/*.py", False),
        ("src/a.py", "**", True),
    ],
)
def test_match_glob(rel_path, pattern, expected):
    assert match_glob(rel_path, pattern) is expected


@pytest.mark.parametrize(
    "a, b, expected",
    [
        ("src/a.py", "src/a.py", True),
        ("./src/a.py", "src/a.py", True),
        ("src/a.py", "src/b.py", False),
        ("src/a.py", "src/*.py", True),
        ("src/*.py", "src/a.py", True),
        ("src/**", "src/a.py", True),
        ("src/a.py", "src/**", True),
        ("src/**", "docs/**", False),
        ("tests/**", "tests/test_x.py", True),
        ("src/*.py", "src/*.md", False),
        ("src/*.py", "src/a*.py", True),
        ("src/*.py", "src/b*.py", True),
        ("*.py", "*.md", False),
        ("*.py", "a*.py", True),
        ("src/a.py", "docs/a.py", False),
    ],
)
def test_globs_overlap(a, b, expected):
    assert globs_overlap(a, b) is expected
    assert globs_overlap(b, a) is expected
