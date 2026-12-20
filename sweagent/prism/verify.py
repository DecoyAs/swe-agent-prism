"""Verification oracle and receipts.

Ported from PRISM (MIT, (c) Atharva Shete), ``prism/verify.py``.

The oracle decides; the harness only reports the highest tier it actually
reached. Tiers:

* 0 — nothing available  -> ``UNVERIFIED`` (never silent, never "done").
* 1 — the repo's own tests, in a clean run after reverting any test-file edits.
* 2 — held-out tests the worker never saw, injected at grade time.

Held-out layout::

    .prism/heldout/test_*.py          # global: injected for every gate
    .prism/heldout/<task-id>/test_*.py  # injected only for that subtask's gate,
                                        # and for the plan-final gate

The word ``verified`` is only printed when an actor other than the implementer
confirmed the result: a held-out oracle (tier 2). Tier 1 passes are labelled
``tests: pass`` (self-run in single mode).
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

from .config import ProjectConfig
from .files import iter_files
from .models import Verification
from .plan import match_glob

TEST_TIMEOUT_SECONDS = 300
_TEST_DEF = re.compile(r"^\s*(?:async\s+)?def\s+test_\w+\s*\(", re.MULTILINE)


def resolve_cmd(cmd: list[str]) -> list[str]:
    """Use the current interpreter for a leading ``python`` token."""
    if not cmd:
        return []
    if cmd[0].lower() in ("python", "python3", "py"):
        return [sys.executable, *cmd[1:]]
    return list(cmd)


def run_oracle(workspace: Path, cmd: list[str], timeout: int = TEST_TIMEOUT_SECONDS) -> tuple[int, str]:
    resolved = resolve_cmd(cmd)
    try:
        proc = subprocess.run(
            resolved,
            cwd=str(workspace),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, f"oracle timed out after {timeout}s"
    except FileNotFoundError as exc:
        return 127, f"oracle command not found: {exc}"


def _counts(output: str, returncode: int) -> str:
    passed = re.search(r"(\d+) passed", output)
    failed = re.search(r"(\d+) failed", output)
    errors = re.search(r"(\d+) errors?", output)
    parts = []
    if failed:
        parts.append(f"{failed.group(1)} failed")
    if errors:
        parts.append(f"{errors.group(1)} error{'s' if errors.group(1) != '1' else ''}")
    if passed:
        parts.append(f"{passed.group(1)} passed")
    if not parts:
        return f"exit code {returncode}"
    return ", ".join(parts)


def _is_test_path(rel: str, project: ProjectConfig) -> bool:
    if any(match_glob(rel, pattern) for pattern in project.test_paths):
        return True
    target = project.heldout_target.rstrip("/") + "/"
    return rel == target.rstrip("/") or rel.startswith(target)


def revert_test_edits(workspace: Path, project: ProjectConfig, before: dict[str, bytes] | None) -> list[str]:
    """Undo any worker change to test files, restoring the pre-subtask bytes."""
    if before is None:
        return []
    ws = Path(workspace)
    reverted: list[str] = []
    current = iter_files(ws)
    for rel in current:
        if not _is_test_path(rel, project):
            continue
        target = ws / rel
        original = before.get(rel)
        if original is None:
            target.unlink()
            reverted.append(rel)
        elif target.read_bytes() != original:
            target.write_bytes(original)
            reverted.append(rel)
    for rel, data in before.items():
        if _is_test_path(rel, project) and not (ws / rel).exists():
            (ws / rel).parent.mkdir(parents=True, exist_ok=True)
            (ws / rel).write_bytes(data)
            reverted.append(rel)
    return sorted(set(reverted))


def heldout_files(workspace: Path, project: ProjectConfig, *, task_id: str | None = None, final: bool = False) -> list[Path]:
    """Held-out test files in scope for this gate.

    * root-level ``*.py`` under ``heldout_dir``: always in scope
    * ``heldout_dir/<task_id>/**/*.py``: only for that task's gate
    * ``final=True`` or ``task_id is None``: every ``*.py`` in scope
    """
    src = Path(workspace) / project.heldout_dir
    if not src.is_dir():
        return []
    selected: list[Path] = []
    for path in sorted(src.rglob("*.py")):
        if not path.is_file() or path.name.startswith("__"):
            continue
        rel = path.relative_to(src)
        if final or task_id is None:
            selected.append(path)
        elif len(rel.parts) == 1:
            selected.append(path)
        elif rel.parts[0] == task_id:
            selected.append(path)
    return selected


def _count_test_functions(files: list[Path]) -> int:
    total = 0
    for path in files:
        try:
            total += len(_TEST_DEF.findall(path.read_text(encoding="utf-8", errors="replace")))
        except OSError:
            pass
    return total


def _receipt(
    *,
    tier: int,
    passed: bool,
    summary: str,
    worker_model: str,
    layer: str,
    cost_usd: float,
    heldout_n: int = 0,
) -> str:
    cost = f"${cost_usd:.4f}"
    if tier == 0:
        return f"UNVERIFIED · no test oracle configured · {cost}"
    if not passed:
        return f"FAIL · tier {tier} · {summary} · worker={worker_model} · {cost}"
    if tier >= 2:
        return (
            f"verified: tier 2 · {summary} · {heldout_n} held-out · "
            f"worker={worker_model} · {cost}"
        )
    if layer == "single":
        return f"tests: pass (self-run) · tier 1 · no independent verifier · {cost}"
    return f"tests: pass · tier 1 · no held-out oracle · worker={worker_model} · {cost}"


def verify(
    workspace: Path,
    project: ProjectConfig,
    *,
    before: dict[str, bytes] | None = None,
    worker_model: str = "worker",
    layer: str = "single",
    cost_usd: float = 0.0,
    task_id: str | None = None,
    final: bool = False,
) -> Verification:
    """Run the oracle ladder and return a receipt. Never guesses a pass."""
    ws = Path(workspace)
    reverted = revert_test_edits(ws, project, before)
    cmd = list(project.test_cmd)

    if not cmd:
        summary = "no test oracle configured"
        return Verification(
            tier=0,
            passed=False,
            oracle="none",
            summary=summary,
            receipt=_receipt(tier=0, passed=False, summary=summary, worker_model=worker_model, layer=layer, cost_usd=cost_usd),
            output="",
            test_edits_reverted=reverted,
        )

    # --- tier 1: the repo's own tests -----------------------------------
    code1, out1 = run_oracle(ws, cmd, timeout=project.test_timeout)
    if code1 != 0:
        summary = f"tests failed ({_counts(out1, code1)})"
        return Verification(
            tier=1,
            passed=False,
            oracle="tests",
            summary=summary,
            receipt=_receipt(tier=1, passed=False, summary=summary, worker_model=worker_model, layer=layer, cost_usd=cost_usd),
            output=out1,
            test_edits_reverted=reverted,
        )

    # --- tier 2: held-out tests, injected at grade time ------------------
    hidden = heldout_files(ws, project, task_id=task_id, final=final)
    if not hidden:
        summary = f"tests pass ({_counts(out1, code1)})"
        return Verification(
            tier=1,
            passed=True,
            oracle="tests",
            summary=summary,
            receipt=_receipt(tier=1, passed=True, summary=summary, worker_model=worker_model, layer=layer, cost_usd=cost_usd),
            output=out1,
            test_edits_reverted=reverted,
        )

    hidden_root = ws / project.heldout_dir
    target = ws / project.heldout_target
    if target.exists():
        shutil.rmtree(target)
    for source in hidden:
        rel = source.relative_to(hidden_root)
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    total_hidden = _count_test_functions(hidden)
    try:
        code2, out2 = run_oracle(ws, cmd, timeout=project.test_timeout)
    finally:
        shutil.rmtree(target, ignore_errors=True)

    if code2 != 0:
        summary = f"held-out tests failed ({_counts(out2, code2)})"
        return Verification(
            tier=2,
            passed=False,
            oracle="heldout",
            summary=summary,
            receipt=_receipt(tier=2, passed=False, summary=summary, worker_model=worker_model, layer=layer, cost_usd=cost_usd),
            output=(out1 + "\n--- held-out ---\n" + out2).strip(),
            test_edits_reverted=reverted,
        )

    summary = f"tests pass ({_counts(out2, code2)})"
    return Verification(
        tier=2,
        passed=True,
        oracle="heldout",
        summary=summary,
        receipt=_receipt(
            tier=2,
            passed=True,
            summary=summary,
            worker_model=worker_model,
            layer=layer,
            cost_usd=cost_usd,
            heldout_n=total_hidden,
        ),
        output=out2,
        test_edits_reverted=reverted,
    )
