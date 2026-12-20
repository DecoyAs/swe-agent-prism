"""PLAN.md as a file: parse, render, validate, digest, and track task state.

The plan is the source of truth. Everything here is stdlib-only and
round-trips: ``parse_plan_text(render_plan_md(plan)) == plan``.

Ported from PRISM (MIT, (c) Atharva Shete).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .models import Plan, PlanTask

PLAN_FILENAME = "PLAN.md"
STATE_REL = ".prism/plan.state.json"
VALID_STATUSES = ("pending", "in_progress", "done", "failed")

_TITLE_RE = re.compile(r"^#\s*plan\s*:\s*(?P<title>\S.*)$", re.IGNORECASE)
_TASK_RE = re.compile(r"^##\s+(?P<id>[A-Za-z0-9_-]+)\.\s+(?P<rest>.+)$")
_OWNED_RE = re.compile(
    r"^(?P<title>.+?)\s*(?:—|–|--)\s*owned\s*:\s*(?P<owns>.*)$",
    re.IGNORECASE,
)
_KEYWORD_RE = re.compile(r"^(goal|depends\s+on|do\s+not\s+touch)\s*:\s*(?P<value>.*)$", re.IGNORECASE)
_GENERIC_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9 _/-]*\s*:")
_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")

_KEY_CANON = {
    "goal": "Goal",
    "depends on": "Depends on",
    "do not touch": "Do not touch",
}


class PlanError(ValueError):
    """A malformed plan, or a plan that failed validation.

    ``line`` is set when the error came from a specific line of text
    (1-based), otherwise it is ``None``.
    """

    line: int | None = None

    def __init__(self, message: str, line: int | None = None) -> None:
        super().__init__(message)
        self.line = line


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _norm(path: str) -> str:
    """Normalize a path or glob: forward slashes, no leading ``./``."""
    p = path.strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p


def _split_list(value: str) -> list[str]:
    """Split a comma-separated glob list, stripping backticks and spaces."""
    items: list[str] = []
    for part in value.split(","):
        item = part.strip().strip("`").strip()
        if item:
            items.append(item)
    return items


def _parse_deps(value: str) -> list[str]:
    v = value.strip().strip("`").strip().lower()
    if v in ("", "none", "(none)"):
        return []
    return _split_list(value)


def _parse_globs(value: str) -> list[str]:
    return _split_list(value)


def parse_plan_text(text: str) -> Plan:
    """Parse PLAN.md text into a :class:`Plan`.

    Raises :class:`PlanError` with ``line`` set for grammar errors.
    """
    lines = text.splitlines()

    # First non-blank line must be the title.
    idx = 0
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    if idx >= len(lines):
        raise PlanError("plan is empty: expected '# Plan: <title>'", line=1)
    title_match = _TITLE_RE.match(lines[idx].strip())
    if not title_match:
        raise PlanError(
            "first non-blank line must be '# Plan: <title>'", line=idx + 1
        )
    title = title_match.group("title").strip()

    tasks: list[PlanTask] = []
    cur: dict | None = None

    def flush() -> None:
        nonlocal cur
        if cur is None:
            return
        goal = " ".join(cur["goal_parts"]).strip()
        if "Goal" not in cur["seen"]:
            raise PlanError(
                f"task {cur['id']!r} has no Goal: line", line=cur["line"]
            )
        if not goal:
            raise PlanError(
                f"task {cur['id']!r} has an empty Goal:", line=cur["line"]
            )
        tasks.append(
            PlanTask(
                id=cur["id"],
                title=cur["title"],
                goal=goal,
                owns=cur["owns"],
                do_not_touch=cur["do_not_touch"],
                depends_on=cur["depends_on"],
            )
        )
        cur = None

    for lineno, raw in enumerate(lines[idx + 1 :], start=idx + 2):
        line = raw.strip()
        if not line:
            continue

        if line.startswith("##"):
            task_match = _TASK_RE.match(line)
            if not task_match:
                raise PlanError(
                    "malformed task heading: expected '## <id>. <title> — owned: <globs>'",
                    line=lineno,
                )
            flush()
            task_id = task_match.group("id")
            rest = task_match.group("rest").strip()
            owned_match = _OWNED_RE.match(rest)
            if not owned_match:
                raise PlanError(
                    f"task {task_id!r} heading is missing '— owned: <globs>'",
                    line=lineno,
                )
            task_title = owned_match.group("title").strip()
            if not task_title:
                raise PlanError(f"task {task_id!r} has an empty title", line=lineno)
            owns = _parse_globs(owned_match.group("owns"))
            if not owns:
                raise PlanError(
                    f"task {task_id!r} has an empty owned list", line=lineno
                )
            cur = {
                "id": task_id,
                "title": task_title,
                "owns": owns,
                "goal_parts": [],
                "depends_on": [],
                "do_not_touch": [],
                "seen": set(),
                "line": lineno,
            }
            continue

        if cur is None:
            raise PlanError(
                "unexpected content before the first task heading", line=lineno
            )

        keyword_match = _KEYWORD_RE.match(line)
        if keyword_match:
            key = " ".join(keyword_match.group(1).lower().split())
            canonical = _KEY_CANON[key]
            if canonical in cur["seen"]:
                raise PlanError(
                    f"duplicate {canonical + ':'!r} in task {cur['id']!r}",
                    line=lineno,
                )
            cur["seen"].add(canonical)
            value = keyword_match.group("value").strip()
            if canonical == "Goal":
                if value:
                    cur["goal_parts"].append(value)
            elif canonical == "Depends on":
                cur["depends_on"] = _parse_deps(value)
            else:
                cur["do_not_touch"] = _parse_globs(value)
            continue

        generic_key = _GENERIC_KEY_RE.match(line)
        if generic_key:
            raise PlanError(
                f"unknown key {generic_key.group(0).rstrip(':').strip()!r} "
                f"in task {cur['id']!r}",
                line=lineno,
            )

        # Free text continues the goal.
        cur["goal_parts"].append(line)

    flush()
    return Plan(title=title, tasks=tasks)


# ---------------------------------------------------------------------------
# Rendering & digest
# ---------------------------------------------------------------------------


def render_plan_md(plan: Plan) -> str:
    """Render a plan in the canonical PLAN.md format."""
    lines: list[str] = [f"# Plan: {plan.title}", ""]
    for task in plan.tasks:
        lines.append(
            f"## {task.id}. {task.title} — owned: {', '.join(task.owns)}"
        )
        lines.append(f"Goal: {task.goal}")
        lines.append(f"Depends on: {', '.join(task.depends_on) or 'none'}")
        do_not_touch = ", ".join(task.do_not_touch)
        lines.append(f"Do not touch: {do_not_touch}" if do_not_touch else "Do not touch:")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def plan_digest(plan: Plan) -> str:
    """Stable short digest of a plan: first 12 hex chars of sha256(render)."""
    return hashlib.sha256(render_plan_md(plan).encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _find_cycle(tasks: list[PlanTask]) -> list[str] | None:
    """Return one dependency cycle as ``[a, b, a]``, or ``None``."""
    known = {task.id for task in tasks}
    graph = {
        task.id: [dep for dep in task.depends_on if dep in known] for task in tasks
    }
    white, gray, black = 0, 1, 2
    color = {task_id: white for task_id in graph}
    stack: list[str] = []

    def visit(node: str) -> list[str] | None:
        color[node] = gray
        stack.append(node)
        for dep in graph.get(node, []):
            state = color.get(dep, black)
            if state == gray:
                start = stack.index(dep)
                return stack[start:] + [dep]
            if state == white:
                found = visit(dep)
                if found is not None:
                    return found
        stack.pop()
        color[node] = black
        return None

    for task_id in graph:
        if color[task_id] == white:
            found = visit(task_id)
            if found is not None:
                return found
    return None


def validate_plan(plan: Plan) -> list[str]:
    """Return a list of human-readable problems. Empty means valid."""
    errors: list[str] = []

    if not plan.tasks:
        errors.append("plan has no tasks")

    seen_ids: set[str] = set()
    for task in plan.tasks:
        if not _ID_RE.match(task.id):
            errors.append(
                f"invalid task id {task.id!r}: must match "
                f"^[A-Za-z][A-Za-z0-9_-]*$"
            )
        if task.id in seen_ids:
            errors.append(f"duplicate task id {task.id!r}")
        seen_ids.add(task.id)
        if not task.title.strip():
            errors.append(f"task {task.id!r} has an empty title")
        if not task.owns:
            errors.append(f"task {task.id!r} has no owned globs")
        for glob in task.owns:
            if not glob.strip():
                errors.append(f"task {task.id!r} has an empty owned glob")

    ids = {task.id for task in plan.tasks}
    for task in plan.tasks:
        for dep in task.depends_on:
            if dep == task.id:
                errors.append(f"task {task.id!r} depends on itself")
            elif dep not in ids:
                errors.append(
                    f"task {task.id!r} depends on unknown task {dep!r}"
                )

    cycle = _find_cycle(plan.tasks)
    if cycle is not None:
        errors.append("dependency cycle: " + " -> ".join(cycle))

    for i, first in enumerate(plan.tasks):
        for second in plan.tasks[i + 1 :]:
            for a in first.owns:
                for b in second.owns:
                    if globs_overlap(a, b):
                        errors.append(
                            f"tasks {first.id!r} and {second.id!r} own "
                            f"overlapping globs: {a!r} vs {b!r}"
                        )

    return errors


# ---------------------------------------------------------------------------
# Workspace I/O
# ---------------------------------------------------------------------------


def load_plan(workspace: Path) -> Plan:
    """Read and validate ``<workspace>/PLAN.md``."""
    path = Path(workspace) / PLAN_FILENAME
    if not path.exists():
        raise FileNotFoundError(f"{PLAN_FILENAME} not found in {workspace}")
    plan = parse_plan_text(path.read_text(encoding="utf-8"))
    errors = validate_plan(plan)
    if errors:
        raise PlanError("invalid plan: " + "; ".join(errors))
    return plan


def write_plan_md(workspace: Path, plan: Plan) -> Path:
    """Validate then write the canonical PLAN.md. Returns its path."""
    errors = validate_plan(plan)
    if errors:
        raise PlanError("invalid plan: " + "; ".join(errors))
    path = Path(workspace) / PLAN_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        render_plan_md(plan), encoding="utf-8", newline="\n"
    )
    return path


# ---------------------------------------------------------------------------
# Task state
# ---------------------------------------------------------------------------


def _state_path(workspace: Path) -> Path:
    return Path(workspace) / STATE_REL


def load_state(workspace: Path) -> dict[str, str]:
    """Load ``.prism/plan.state.json``. Missing file means ``{}``."""
    path = _state_path(workspace)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise PlanError(f"malformed state file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise PlanError(f"state file {path} must contain a JSON object")
    state: dict[str, str] = {}
    for task_id, status in data.items():
        if not isinstance(task_id, str) or not isinstance(status, str):
            raise PlanError(
                f"state file {path} must map task ids to status strings"
            )
        if status not in VALID_STATUSES:
            raise PlanError(
                f"invalid status {status!r} for task {task_id!r}; "
                f"expected one of {', '.join(VALID_STATUSES)}"
            )
        state[task_id] = status
    return state


def save_state(workspace: Path, state: dict[str, str]) -> None:
    """Write state as sorted-key, 2-space-indented JSON."""
    path = _state_path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(dict(sorted(state.items())), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def set_task_status(workspace: Path, task_id: str, status: str) -> None:
    """Set one task's status, persisting the whole state file."""
    if status not in VALID_STATUSES:
        raise PlanError(
            f"invalid status {status!r}; expected one of "
            f"{', '.join(VALID_STATUSES)}"
        )
    state = load_state(workspace)
    state[task_id] = status
    save_state(workspace, state)


def task_status(workspace: Path, task_id: str) -> str:
    """Status of one task; defaults to ``"pending"``."""
    return load_state(workspace).get(task_id, "pending")


def ready_tasks(plan: Plan, state: dict[str, str]) -> list[PlanTask]:
    """Pending tasks whose every dependency is ``"done"``, in plan order."""
    ready: list[PlanTask] = []
    for task in plan.tasks:
        if state.get(task.id, "pending") != "pending":
            continue
        if all(state.get(dep, "pending") == "done" for dep in task.depends_on):
            ready.append(task)
    return ready


# ---------------------------------------------------------------------------
# Globs
# ---------------------------------------------------------------------------


def _has_wild(pattern: str) -> bool:
    return "*" in pattern or "?" in pattern


def _glob_regex(pattern: str) -> re.Pattern[str]:
    parts: list[str] = []
    i = 0
    while i < len(pattern):
        char = pattern[i]
        if char == "*":
            if pattern[i : i + 2] == "**":
                if pattern[i + 2 : i + 3] == "/":
                    parts.append("(?:.*/)?")
                    i += 3
                else:
                    parts.append(".*")
                    i += 2
            else:
                parts.append("[^/]*")
                i += 1
        elif char == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(char))
            i += 1
    return re.compile("".join(parts))


def match_glob(rel_path: str, pattern: str) -> bool:
    """Full-match a workspace-relative path against a glob pattern."""
    path = _norm(rel_path)
    pat = _norm(pattern)
    if not _has_wild(pat):
        return path == pat
    return _glob_regex(pat).fullmatch(path) is not None


def _literal_prefix(pattern: str) -> str:
    """The leading run of a pattern with no wildcards."""
    for i, char in enumerate(pattern):
        if char in "*?":
            return pattern[:i]
    return pattern


def _affixes(pattern: str) -> tuple[str, str]:
    """Static prefix before the first wildcard and suffix after the last."""
    first = len(pattern)
    last = -1
    for i, char in enumerate(pattern):
        if char in "*?":
            first = min(first, i)
            last = i
    prefix = pattern[:first]
    suffix = pattern[last + 1 :] if last >= 0 else ""
    return prefix, suffix


def _split_dir(pattern: str) -> tuple[str, str]:
    """Split a wildcard pattern into its static directory and component."""
    prefix = _literal_prefix(pattern)
    component_start = len(prefix)
    if "/" in prefix:
        directory, head = prefix.rsplit("/", 1)
        component = head + pattern[component_start:]
        return directory, component
    return "", pattern


def _component_overlap(a: str, b: str) -> bool:
    """Conservative overlap check for two single path components."""
    a_wild = _has_wild(a)
    b_wild = _has_wild(b)
    if not a_wild and not b_wild:
        return a == b
    if not a_wild:
        return match_glob(a, b)
    if not b_wild:
        return match_glob(b, a)
    a_prefix, a_suffix = _affixes(a)
    b_prefix, b_suffix = _affixes(b)
    if not (
        a_prefix.startswith(b_prefix) or b_prefix.startswith(a_prefix)
    ):
        return False
    if a_suffix and b_suffix:
        if not (
            a_suffix.endswith(b_suffix) or b_suffix.endswith(a_suffix)
        ):
            return False
    return True


def globs_overlap(a: str, b: str) -> bool:
    """Conservative check: could two owned globs claim the same file?"""
    left = _norm(a)
    right = _norm(b)
    if left == right:
        return True

    left_wild = _has_wild(left)
    right_wild = _has_wild(right)
    if not left_wild and not right_wild:
        return False
    if not left_wild:
        return match_glob(left, right)
    if not right_wild:
        return match_glob(right, left)

    # "<dir>/**" swallows anything whose literal prefix lives under <dir>/.
    if left.endswith("/**"):
        directory = left[:-3]
        if _literal_prefix(right).startswith(directory + "/"):
            return True
    if right.endswith("/**"):
        directory = right[:-3]
        if _literal_prefix(left).startswith(directory + "/"):
            return True

    # Other recursive patterns: only the rules above are claimed.
    if "**" in left or "**" in right:
        return False

    left_dir, left_component = _split_dir(left)
    right_dir, right_component = _split_dir(right)
    if left_dir != right_dir:
        return False
    return _component_overlap(left_component, right_component)
