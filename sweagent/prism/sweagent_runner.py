"""Bridge between the PRISM orchestration layer and SWE-agent's own agent loop.

This module knows how to turn SWE-agent YAML configs/CLI args into a
``RunSingleConfig``, how to build a plain chat model for the PRISM planner, how
to prepare a clean scratch repository for one subtask attempt, how to apply the
git patch SWE-agent produced back onto the real workspace, and how to run one
subtask through ``RunSingle`` and report its stats as a ``SubtaskRunResult``.
"""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Any, cast

from sweagent.agent.agents import DefaultAgentConfig, RetryAgentConfig, ShellAgentConfig
from sweagent.agent.models import GenericAPIModelConfig, InstanceStats, LiteLLMModel
from sweagent.agent.problem_statement import TextProblemStatement
from sweagent.environment.repo import LocalRepoConfig
from sweagent.prism.files import iter_files
from sweagent.prism.models import PlannerResult, PlanTask, SubtaskRunResult
from sweagent.prism.prompts import PLANNER_SYSTEM, worker_problem_statement
from sweagent.run.common import BasicCLI
from sweagent.run.hooks.abstract import RunHook
from sweagent.run.run_single import RunSingle, RunSingleConfig
from sweagent.tools.parsing import ThoughtActionParser
from sweagent.tools.tools import ToolConfig


def build_run_config(
    config_files: list[Path] | None = None,
    extra_args: list[str] | None = None,
) -> RunSingleConfig:
    """Build a ``RunSingleConfig`` the same way ``sweagent run`` does.

    ``BasicCLI`` loads the given YAML files (or ``config/default.yaml`` when
    none are given) and applies the remaining CLI arguments on top.
    """
    args: list[str] = []
    for config_file in config_files or []:
        args += ["--config", str(config_file)]
    args += list(extra_args or [])
    return cast(RunSingleConfig, BasicCLI(RunSingleConfig, help_text="").get_config(args))


def _first_agent_model(config: RunSingleConfig) -> Any:
    agent = config.agent
    if isinstance(agent, RetryAgentConfig):
        if not agent.agent_configs:
            msg = "Retry agent has no agent_configs"
            raise ValueError(msg)
        return agent.agent_configs[0].model
    if isinstance(agent, (DefaultAgentConfig, ShellAgentConfig)):
        return agent.model
    msg = f"Unsupported agent config: {type(agent).__name__}"
    raise ValueError(msg)


def model_name_from_config(config: RunSingleConfig) -> str:
    """Return the configured model name (first agent for retry agents)."""
    model = _first_agent_model(config)
    name = getattr(model, "name", None)
    if not name:
        msg = f"Model config {type(model).__name__} has no model name"
        raise ValueError(msg)
    return str(name)


def generic_model_config(config: RunSingleConfig) -> GenericAPIModelConfig:
    """Return the (first) generic API model config, rejecting replay/human models."""
    model = _first_agent_model(config)
    # Replay/human/instant models subclass GenericAPIModelConfig, but they cannot plan.
    if type(model) is not GenericAPIModelConfig:
        msg = f"Model config {type(model).__name__} is not a GenericAPIModelConfig"
        raise ValueError(msg)
    return model


def set_model_name(config: RunSingleConfig, name: str) -> RunSingleConfig:
    """Return a deep copy of *config* with the agent model name set to *name*."""
    updated = config.model_copy(deep=True)
    agent = updated.agent
    if isinstance(agent, RetryAgentConfig):
        models = [agent_config.model for agent_config in agent.agent_configs]
    else:
        models = [agent.model]
    for model in models:
        if not hasattr(model, "name"):
            msg = f"Model config {type(model).__name__} has no 'name' attribute"
            raise ValueError(msg)
        model.name = name
    return updated


class LiteLLMPlanner:
    """Call a generic API model as a plain chat model for PRISM planning."""

    def __init__(self, model_config: GenericAPIModelConfig, *, model: Any = None):
        if model is not None:
            self.model = model
        else:
            # ThoughtActionParser means no function-calling tools are sent.
            tools = ToolConfig(parse_function=ThoughtActionParser())
            self.model = LiteLLMModel(model_config.model_copy(deep=True), tools)

    def __call__(self, task: str) -> PlannerResult:
        history = [
            {"role": "system", "content": PLANNER_SYSTEM},
            {"role": "user", "content": task},
        ]
        before: InstanceStats = self.model.stats.model_copy(deep=True)
        out = self.model.query(history)
        delta = self.model.stats - before
        return PlannerResult(
            text=str(out.get("message") or ""),
            cost_usd=float(delta.instance_cost),
            calls=int(delta.api_calls),
        )


def planner_from_config(config: RunSingleConfig, *, planner_model: str | None = None) -> LiteLLMPlanner:
    """Create a planner from a SWE-agent config, optionally overriding the model."""
    model_config = generic_model_config(config)
    if planner_model:
        model_config = model_config.model_copy(deep=True)
        model_config.name = planner_model
    return LiteLLMPlanner(model_config)


def _rmtree(path: Path) -> None:
    """Remove a directory tree, including read-only git object files on Windows."""

    def _handle_readonly(func, target, _excinfo):
        os.chmod(target, stat.S_IWRITE)
        func(target)

    shutil.rmtree(path, onerror=_handle_readonly)


def _git(args: list[str], cwd: Path) -> None:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        msg = f"git {' '.join(args)} failed in {cwd} (exit {proc.returncode}): {detail}"
        raise RuntimeError(msg)


def make_scratch_repo(workspace: Path, dest: Path) -> Path:
    """Create a fresh git repo at *dest* from the non-ignored files of *workspace*.

    ``PLAN.md`` is skipped so the worker does not see the orchestration plan.
    """
    workspace = Path(workspace)
    dest = Path(dest)
    if dest.exists():
        _rmtree(dest)
    dest.mkdir(parents=True)
    for rel in iter_files(workspace):
        if rel == "PLAN.md":
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(workspace / rel, target)
    _git(["init", "-q"], dest)
    _git(["-c", "user.name=prism", "-c", "user.email=prism@localhost", "add", "-A"], dest)
    _git(
        ["-c", "user.name=prism", "-c", "user.email=prism@localhost", "commit", "-q", "--allow-empty", "-m", "prism: subtask base"],
        dest,
    )
    return dest


class PatchApplyError(RuntimeError):
    """Raised when a patch produced by SWE-agent cannot be applied."""


def apply_patch(workspace: Path, patch_text: str) -> bool:
    """Apply a unified diff to *workspace* with ``git apply``.

    Returns False for an empty patch; works even if *workspace* is not a git repo.
    """
    if not patch_text or not patch_text.strip():
        return False
    fd, patch_path = tempfile.mkstemp(prefix="prism-", suffix=".patch")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(patch_text)
        proc = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", patch_path],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()[-2000:]
            msg = f"git apply failed (exit {proc.returncode}): {detail}"
            raise PatchApplyError(msg)
        return True
    finally:
        try:
            os.unlink(patch_path)
        except OSError:
            pass


class _ResultCollector(RunHook):
    """Remember the ``AgentRunResult`` passed to ``on_instance_completed``."""

    def __init__(self):
        self.result: Any = None

    def on_instance_completed(self, *, result):
        self.result = result


class SWEAgentSubtaskRunner:
    """Run one PRISM subtask through SWE-agent's own ``RunSingle`` loop.

    Each attempt runs SWE-agent in a scratch copy of the workspace, then applies
    the produced git patch to the real workspace and returns cost/call stats.
    """

    def __init__(self, base_config: RunSingleConfig, *, runs_rel: str = ".prism/runs"):
        self.base_config = base_config
        self.runs_rel = runs_rel

    def run(
        self,
        task: PlanTask,
        *,
        workspace: Path,
        feedback: str | None,
        attempt: int,
        role: str,
        model: str = "",
    ) -> SubtaskRunResult:
        workspace = Path(workspace)
        run_dir = workspace / self.runs_rel / f"{task.id}-attempt{attempt}"
        if run_dir.exists():
            _rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)

        scratch = make_scratch_repo(workspace, run_dir / "repo")

        cfg = self.base_config.model_copy(deep=True)
        if model:
            cfg = set_model_name(cfg, model)
        cfg.env.repo = LocalRepoConfig(path=scratch, base_commit="HEAD")
        cfg.problem_statement = TextProblemStatement(
            text=worker_problem_statement(task, feedback=feedback),
            id=f"prism-{task.id}-a{attempt}",
        )
        cfg.output_dir = run_dir / "sweagent"
        cfg.actions.open_pr = False
        cfg.actions.apply_patch_locally = False

        collector = _ResultCollector()
        try:
            run = RunSingle.from_config(cfg)
            run.add_hook(collector)
            run.run()
        except Exception as exc:
            return SubtaskRunResult(model=model, error=f"{type(exc).__name__}: {exc}")

        if collector.result is None:
            return SubtaskRunResult(model=model, error="SWE-agent returned no result")

        info = collector.result.info
        stats = info.get("model_stats") or {}
        cost = float(stats.get("instance_cost", 0.0))
        calls = int(stats.get("api_calls", 0))
        patch = str(info.get("submission") or "")
        exit_status = str(info.get("exit_status") or "")
        resolved_model = model or model_name_from_config(cfg)

        if patch.strip():
            try:
                apply_patch(workspace, patch)
            except PatchApplyError as exc:
                return SubtaskRunResult(
                    cost_usd=cost,
                    calls=calls,
                    model=resolved_model,
                    patch=patch,
                    exit_status=exit_status,
                    error=f"patch apply failed: {exc}",
                )

        return SubtaskRunResult(
            cost_usd=cost,
            calls=calls,
            model=resolved_model,
            patch=patch,
            exit_status=exit_status,
            error=None,
        )
