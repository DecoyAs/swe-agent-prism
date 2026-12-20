"""Tests for the ported PRISM verification oracle (``sweagent.prism.verify``)."""
from __future__ import annotations

import sys
from pathlib import Path

from sweagent.prism.config import ProjectConfig
from sweagent.prism.files import snapshot_files
from sweagent.prism.verify import (
    TEST_TIMEOUT_SECONDS,
    heldout_files,
    resolve_cmd,
    revert_test_edits,
    run_oracle,
    verify,
)

PYTEST_CMD = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _project(**overrides) -> ProjectConfig:
    project = ProjectConfig(test_cmd=list(PYTEST_CMD))
    for key, value in overrides.items():
        setattr(project, key, value)
    return project


def _passing_ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    _write(ws / "tests" / "test_app.py", "def test_ok():\n    assert 1 + 1 == 2\n")
    return ws


# ---------------------------------------------------------------------------
# Tier 0 / tier 1
# ---------------------------------------------------------------------------


def test_tier0_unverified_when_no_test_cmd(tmp_path: Path):
    project = _project(test_cmd=[])
    result = verify(tmp_path, project, worker_model="w", cost_usd=0.0)
    assert result.tier == 0 and result.passed is False
    assert result.oracle == "none"
    assert result.summary == "no test oracle configured"
    assert result.receipt == "UNVERIFIED · no test oracle configured · $0.0000"
    assert result.receipt.startswith("UNVERIFIED")
    assert result.output == ""
    assert result.test_edits_reverted == []


def test_tier1_fail_reports_counts_and_fail_receipt(tmp_path: Path):
    ws = _passing_ws(tmp_path)
    _write(ws / "tests" / "test_bad.py", "def test_nope():\n    assert False\n")
    result = verify(ws, _project(), worker_model="worker-x", cost_usd=0.1234)
    assert result.tier == 1 and result.passed is False
    assert result.oracle == "tests"
    assert "1 failed" in result.summary and "1 passed" in result.summary
    assert result.receipt == (
        "FAIL · tier 1 · tests failed (1 failed, 1 passed) · worker=worker-x · $0.1234"
    )
    assert result.receipt.startswith("FAIL · tier 1 · tests failed")


def test_tier1_pass_without_heldout_never_says_verified(tmp_path: Path):
    ws = _passing_ws(tmp_path)
    project = _project()

    single = verify(ws, project, layer="single", worker_model="m", cost_usd=0.5)
    assert single.tier == 1 and single.passed is True
    assert single.oracle == "tests"
    assert "verified" not in single.receipt
    assert single.receipt == (
        "tests: pass (self-run) · tier 1 · no independent verifier · $0.5000"
    )
    assert single.receipt.startswith("tests: pass (self-run) · tier 1")
    assert "1 passed" in single.summary

    orchestrate = verify(ws, project, layer="orchestrate", worker_model="m", cost_usd=0.5)
    assert orchestrate.tier == 1 and orchestrate.passed is True
    assert "verified" not in orchestrate.receipt
    assert orchestrate.receipt == (
        "tests: pass · tier 1 · no held-out oracle · worker=m · $0.5000"
    )
    assert orchestrate.receipt.startswith("tests: pass · tier 1")


# ---------------------------------------------------------------------------
# Tier 2
# ---------------------------------------------------------------------------


def _heldout_project() -> ProjectConfig:
    return _project()


def test_tier2_pass_injects_heldout_and_cleans_up(tmp_path: Path):
    ws = _passing_ws(tmp_path)
    _write(
        ws / ".prism" / "heldout" / "test_extra.py",
        "def test_secret_one():\n    assert 2 * 2 == 4\n\n"
        "def test_secret_two():\n    assert 'prism'.startswith('p')\n",
    )
    # Log what is visible in the held-out target directory on each oracle run.
    _write(
        ws / "log_and_run.py",
        "import subprocess, sys\n"
        "from pathlib import Path\n"
        "target = Path('tests/_heldout')\n"
        "with open('runs.log', 'a', encoding='utf-8') as fh:\n"
        "    if target.exists():\n"
        "        names = sorted(p.name for p in target.rglob('*.py'))\n"
        "        fh.write('present:' + ','.join(names) + '\\n')\n"
        "    else:\n"
        "        fh.write('absent\\n')\n"
        "code = subprocess.call([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider'])\n"
        "raise SystemExit(code)\n",
    )
    project = _project(test_cmd=[sys.executable, "log_and_run.py"])

    result = verify(ws, project, layer="orchestrate", worker_model="w", cost_usd=0.25)

    assert result.tier == 2 and result.passed is True
    assert result.oracle == "heldout"
    assert "verified: tier 2" in result.receipt
    assert "3 passed" in result.receipt
    assert "2 held-out" in result.receipt
    assert result.receipt == (
        "verified: tier 2 · tests pass (3 passed) · 2 held-out · worker=w · $0.2500"
    )
    assert not (ws / project.heldout_target).exists()
    runs = (ws / "runs.log").read_text(encoding="utf-8").splitlines()
    assert runs == ["absent", "present:test_extra.py"]


def test_tier2_fail_shows_heldout_output_and_cleans_up(tmp_path: Path):
    ws = _passing_ws(tmp_path)
    _write(
        ws / ".prism" / "heldout" / "test_secret.py",
        "def test_secret_fails():\n    assert 1 == 2\n",
    )
    project = _heldout_project()
    result = verify(ws, project, layer="orchestrate", worker_model="w", cost_usd=0.1)

    assert result.tier == 2 and result.passed is False
    assert result.oracle == "heldout"
    assert result.receipt.startswith("FAIL · tier 2 · held-out tests failed")
    assert "1 failed" in result.receipt and "1 passed" in result.receipt
    assert "--- held-out ---" in result.output
    assert "test_secret_fails" in result.output
    assert "1 failed" in result.output
    assert not (ws / project.heldout_target).exists()


# ---------------------------------------------------------------------------
# Held-out scoping
# ---------------------------------------------------------------------------


def test_heldout_files_scoping_per_task_and_final(tmp_path: Path):
    ws = tmp_path
    root = ws / ".prism" / "heldout"
    _write(root / "test_global.py", "def test_g(): pass\n")
    _write(root / "t1" / "test_a.py", "def test_a(): pass\n")
    _write(root / "t1" / "nested" / "test_b.py", "def test_b(): pass\n")
    _write(root / "t2" / "test_c.py", "def test_c(): pass\n")
    _write(root / "__init__.py", "x = 1\n")
    _write(root / "t1" / "__init__.py", "x = 1\n")
    _write(root / "README.md", "not a python test\n")
    project = _project()

    def names(task_id=None, final=False):
        files = heldout_files(ws, project, task_id=task_id, final=final)
        return {p.relative_to(root).as_posix() for p in files}

    assert names(task_id="t1") == {
        "test_global.py",
        "t1/test_a.py",
        "t1/nested/test_b.py",
    }
    assert names(task_id="t2") == {"test_global.py", "t2/test_c.py"}
    assert names(task_id="unknown") == {"test_global.py"}
    all_files = {
        "test_global.py",
        "t1/test_a.py",
        "t1/nested/test_b.py",
        "t2/test_c.py",
    }
    assert names() == all_files
    assert names(task_id="t1", final=True) == all_files
    assert names(task_id="t2", final=True) == all_files

    assert heldout_files(ws, _project(heldout_dir="does/not/exist"), task_id="t1") == []


# ---------------------------------------------------------------------------
# Reverting test edits
# ---------------------------------------------------------------------------


def test_revert_test_edits_restores_modified_deleted_and_removes_added(tmp_path: Path):
    ws = tmp_path
    _write(ws / "src" / "app.py", "VALUE = 1\n")
    _write(ws / "tests" / "test_keep.py", "def test_keep():\n    assert True\n")
    _write(ws / "tests" / "test_deleted.py", "def test_deleted():\n    assert True\n")
    _write(ws / "tests" / "_heldout" / "test_injected.py", "def test_injected():\n    assert True\n")
    before = snapshot_files(ws)

    # Worker tampers with tests and with non-test code.
    _write(ws / "tests" / "test_keep.py", "def test_keep():\n    assert False\n")
    _write(ws / "tests" / "test_sneaky.py", "def test_sneaky():\n    assert True\n")
    (ws / "tests" / "test_deleted.py").unlink()
    _write(ws / "src" / "app.py", "VALUE = 2\n")
    _write(ws / "tests" / "_heldout" / "test_injected.py", "def test_injected():\n    assert False\n")
    _write(ws / "tests" / "_heldout" / "test_added.py", "def test_added():\n    pass\n")

    # ``tests/test_*.py`` covers normal tests; the held-out target is covered
    # by heldout_target rather than the glob.
    project = _project(test_paths=["tests/test_*.py"], heldout_target="tests/_heldout")
    reverted = revert_test_edits(ws, project, before)

    expected = [
        "tests/_heldout/test_added.py",
        "tests/_heldout/test_injected.py",
        "tests/test_deleted.py",
        "tests/test_keep.py",
        "tests/test_sneaky.py",
    ]
    assert reverted == expected
    assert "src/app.py" not in reverted

    assert (ws / "src" / "app.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert (ws / "tests" / "test_keep.py").read_bytes() == before["tests/test_keep.py"]
    assert not (ws / "tests" / "test_sneaky.py").exists()
    assert (ws / "tests" / "test_deleted.py").read_bytes() == before["tests/test_deleted.py"]
    assert (ws / "tests" / "_heldout" / "test_injected.py").read_bytes() == before[
        "tests/_heldout/test_injected.py"
    ]
    assert not (ws / "tests" / "_heldout" / "test_added.py").exists()


def test_revert_test_edits_no_snapshot_is_noop(tmp_path: Path):
    ws = tmp_path
    _write(ws / "tests" / "test_x.py", "changed\n")
    project = _project()
    assert revert_test_edits(ws, project, None) == []
    assert (ws / "tests" / "test_x.py").read_text(encoding="utf-8") == "changed\n"


def test_verify_reverts_test_edits_before_grading(tmp_path: Path):
    ws = tmp_path
    _write(ws / "tests" / "test_x.py", "def test_x():\n    assert True\n")
    before = snapshot_files(ws)
    _write(ws / "tests" / "test_x.py", "def test_x():\n    assert False\n")
    _write(ws / "tests" / "test_sneaky.py", "def test_sneaky():\n    assert True\n")

    result = verify(ws, _project(test_cmd=[]), before=before)

    assert result.test_edits_reverted == ["tests/test_sneaky.py", "tests/test_x.py"]
    assert (ws / "tests" / "test_x.py").read_bytes() == before["tests/test_x.py"]
    assert not (ws / "tests" / "test_sneaky.py").exists()
    assert result.tier == 0 and result.passed is False


# ---------------------------------------------------------------------------
# Helpers: resolve_cmd / run_oracle
# ---------------------------------------------------------------------------


def test_resolve_cmd_uses_current_interpreter():
    assert TEST_TIMEOUT_SECONDS == 300
    assert resolve_cmd(["python", "-m", "pytest"]) == [sys.executable, "-m", "pytest"]
    assert resolve_cmd(["python3", "x.py"]) == [sys.executable, "x.py"]
    assert resolve_cmd(["PY", "-q"]) == [sys.executable, "-q"]
    assert resolve_cmd([sys.executable, "-V"]) == [sys.executable, "-V"]
    assert resolve_cmd([]) == []


def test_run_oracle_timeout_and_missing_command(tmp_path: Path):
    code, out = run_oracle(
        tmp_path,
        [sys.executable, "-c", "import time; time.sleep(5)"],
        timeout=1,
    )
    assert code == 124 and "timed out after 1s" in out

    code, out = run_oracle(tmp_path, ["definitely-not-a-real-binary-xyz"])
    assert code == 127 and "not found" in out
