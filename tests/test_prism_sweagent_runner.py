"""Offline tests for the PRISM <-> SWE-agent runner bridge."""
from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from sweagent.agent.agents import DefaultAgentConfig, RetryAgentConfig, ShellAgentConfig
from sweagent.agent.models import GenericAPIModelConfig, InstanceStats, LiteLLMModel, ReplayModelConfig
from sweagent.agent.problem_statement import TextProblemStatement
from sweagent.environment.repo import LocalRepoConfig
from sweagent.prism import sweagent_runner as runner_mod
from sweagent.prism.models import PlannerResult, PlanTask, SubtaskRunResult
from sweagent.prism.prompts import PLANNER_SYSTEM
from sweagent.prism.sweagent_runner import (
    LiteLLMPlanner,
    PatchApplyError,
    SWEAgentSubtaskRunner,
    apply_patch,
    build_run_config,
    generic_model_config,
    make_scratch_repo,
    model_name_from_config,
    planner_from_config,
    set_model_name,
)
from sweagent.run.run_single import RunSingleConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_YAML = REPO_ROOT / "config" / "default.yaml"
BASH_ONLY_YAML = REPO_ROOT / "config" / "bash_only.yaml"


def git(args: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def make_patch(tmp_path: Path, rel: str = "hello.txt", old: str = "old\n", new: str = "new\n") -> str:
    """Create a unified diff by editing a file in a throwaway git repo."""
    repo = tmp_path / "patchsrc"
    repo.mkdir()
    git(["init", "-q"], repo)
    (repo / rel).write_text(old, encoding="utf-8")
    git(["-c", "user.name=t", "-c", "user.email=t@t", "add", "-A"], repo)
    git(["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "base"], repo)
    (repo / rel).write_text(new, encoding="utf-8")
    return git(["diff"], repo).stdout


def base_config(model: str = "openai/gpt-4o") -> RunSingleConfig:
    return build_run_config([DEFAULT_YAML], ["--agent.model.name", model])


# ---------------------------------------------------------------- config helpers


def test_build_run_config_default_yaml_with_override():
    cfg = build_run_config([DEFAULT_YAML], ["--agent.model.name", "openai/gpt-4o"])
    assert isinstance(cfg, RunSingleConfig)
    assert isinstance(cfg.agent, DefaultAgentConfig)
    assert model_name_from_config(cfg) == "openai/gpt-4o"
    model_cfg = generic_model_config(cfg)
    assert type(model_cfg) is GenericAPIModelConfig
    assert model_cfg.name == "openai/gpt-4o"


def test_build_run_config_bash_only_yaml_with_override():
    cfg = build_run_config([BASH_ONLY_YAML], ["--agent.model.name", "openai/gpt-4o-mini"])
    assert isinstance(cfg, RunSingleConfig)
    assert isinstance(cfg.agent, (DefaultAgentConfig, ShellAgentConfig))
    assert model_name_from_config(cfg) == "openai/gpt-4o-mini"


def test_set_model_name_deep_copies_and_does_not_mutate():
    cfg = base_config("openai/gpt-4o")
    updated = set_model_name(cfg, "anthropic/claude-3-5-sonnet-20240620")
    assert updated is not cfg
    assert model_name_from_config(updated) == "anthropic/claude-3-5-sonnet-20240620"
    assert generic_model_config(updated).name == "anthropic/claude-3-5-sonnet-20240620"
    # original untouched
    assert model_name_from_config(cfg) == "openai/gpt-4o"


def test_set_model_name_retry_agent_updates_every_agent():
    cfg = base_config("openai/gpt-4o")
    retry_agent = RetryAgentConfig.model_construct(
        name="retry_main",
        agent_configs=[
            DefaultAgentConfig(model=GenericAPIModelConfig(name="m1")),
            DefaultAgentConfig(model=GenericAPIModelConfig(name="m2")),
        ],
        retry_loop=None,
    )
    cfg.agent = retry_agent
    assert model_name_from_config(cfg) == "m1"
    assert generic_model_config(cfg).name == "m1"

    updated = set_model_name(cfg, "new-model")
    assert [a.model.name for a in updated.agent.agent_configs] == ["new-model", "new-model"]
    assert [a.model.name for a in cfg.agent.agent_configs] == ["m1", "m2"]


def test_generic_model_config_rejects_non_generic_model():
    cfg = base_config()
    # ReplayModelConfig is a subclass of GenericAPIModelConfig, but cannot plan.
    cfg.agent = DefaultAgentConfig.model_construct(model=ReplayModelConfig.model_construct(name="replay"))
    with pytest.raises(ValueError, match="not a GenericAPIModelConfig"):
        generic_model_config(cfg)


def test_set_model_name_raises_when_model_has_no_name():
    cfg = base_config()
    cfg.agent = DefaultAgentConfig.model_construct(model=SimpleNamespace())
    with pytest.raises(ValueError, match="no 'name' attribute"):
        set_model_name(cfg, "x")


# ---------------------------------------------------------------- scratch repo


def test_make_scratch_repo_excludes_ignored_and_plan(tmp_path):
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "README.md").write_text("hi\n", encoding="utf-8")
    (ws / "PLAN.md").write_text("# Plan\n", encoding="utf-8")
    (ws / ".prism").mkdir()
    (ws / ".prism" / "state.json").write_text("{}", encoding="utf-8")
    (ws / ".git").mkdir()
    (ws / ".git" / "config").write_text("junk", encoding="utf-8")
    (ws / "__pycache__").mkdir()
    (ws / "__pycache__" / "x.pyc").write_bytes(b"junk")
    (ws / ".venv").mkdir()
    (ws / ".venv" / "pyvenv.cfg").write_text("junk", encoding="utf-8")

    dest = tmp_path / "out" / "repo"
    result = make_scratch_repo(ws, dest)
    assert result == dest
    assert (dest / "src" / "a.py").read_text(encoding="utf-8") == "x = 1\n"
    assert (dest / "README.md").exists()
    assert not (dest / "PLAN.md").exists()
    assert not (dest / ".prism").exists()
    assert not (dest / ".venv").exists()
    assert not (dest / "__pycache__").exists()

    # It is a clean git repo with at least one commit.
    assert git(["rev-list", "--count", "HEAD"], dest).stdout.strip() == "1"
    assert git(["status", "--porcelain"], dest).stdout.strip() == ""
    assert "junk" not in (dest / ".git" / "config").read_text(encoding="utf-8")

    # Re-creating replaces stale content.
    (dest / "stale.txt").write_text("stale", encoding="utf-8")
    make_scratch_repo(ws, dest)
    assert not (dest / "stale.txt").exists()


# ---------------------------------------------------------------- apply_patch


def test_apply_patch_to_non_git_workspace(tmp_path):
    patch_text = make_patch(tmp_path)
    ws = tmp_path / "plain_workspace"
    ws.mkdir()
    (ws / "hello.txt").write_text("old\n", encoding="utf-8")

    assert apply_patch(ws, patch_text) is True
    assert (ws / "hello.txt").read_text(encoding="utf-8") == "new\n"
    # git apply outside a repo must not initialize a repository
    assert not (ws / ".git").exists()


def test_apply_patch_empty_returns_false(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    assert apply_patch(ws, "") is False
    assert apply_patch(ws, "   \n\t") is False


def test_apply_patch_garbage_raises(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "hello.txt").write_text("old\n", encoding="utf-8")
    with pytest.raises(PatchApplyError, match="git apply failed"):
        apply_patch(ws, "this is not a unified diff\n")


# ---------------------------------------------------------------- planner


class FakeModel:
    def __init__(self, message: str = "plan text"):
        self.stats = InstanceStats()
        self.message = message
        self.histories: list = []

    def query(self, history):
        self.histories.append(history)
        self.stats.instance_cost += 0.125
        self.stats.api_calls += 1
        return {"message": self.message}


def test_litellm_planner_uses_history_and_returns_deltas():
    fake = FakeModel("the plan")
    planner = LiteLLMPlanner(
        GenericAPIModelConfig(name="openai/gpt-4o", api_key="sk-test", per_instance_cost_limit=0),
        model=fake,
    )
    result = planner("do the thing")
    assert result == PlannerResult(text="the plan", cost_usd=pytest.approx(0.125), calls=1)
    assert fake.histories == [
        [
            {"role": "system", "content": PLANNER_SYSTEM},
            {"role": "user", "content": "do the thing"},
        ]
    ]


def test_litellm_planner_empty_message_and_missing_message():
    planner = LiteLLMPlanner(
        GenericAPIModelConfig(name="openai/gpt-4o", api_key="sk-test", per_instance_cost_limit=0),
        model=FakeModel(""),
    )
    assert planner("task").text == ""

    class EmptyModel(FakeModel):
        def query(self, history):
            super().query(history)
            return {}

    planner2 = LiteLLMPlanner(
        GenericAPIModelConfig(name="openai/gpt-4o", api_key="sk-test", per_instance_cost_limit=0),
        model=EmptyModel(),
    )
    assert planner2("task").text == ""


def test_litellm_planner_real_construction_is_offline_and_non_function_calling():
    planner = LiteLLMPlanner(
        GenericAPIModelConfig(name="openai/gpt-4o", api_key="sk-test", per_instance_cost_limit=0)
    )
    assert isinstance(planner.model, LiteLLMModel)
    assert planner.model.tools.use_function_calling is False


def test_planner_from_config_and_model_override():
    cfg = base_config("openai/gpt-4o")
    planner = planner_from_config(cfg)
    assert isinstance(planner, LiteLLMPlanner)
    assert isinstance(planner.model, LiteLLMModel)
    assert planner.model.config.name == "openai/gpt-4o"

    overridden = planner_from_config(cfg, planner_model="openai/gpt-4o-mini")
    assert overridden.model.config.name == "openai/gpt-4o-mini"
    # original config not mutated
    assert model_name_from_config(cfg) == "openai/gpt-4o"


# ---------------------------------------------------------------- runner


def _task() -> PlanTask:
    return PlanTask(
        id="t1",
        title="Fix greeting",
        goal="Change old to new in hello.txt",
        owns=["hello.txt"],
        do_not_touch=["tests/**"],
    )


def _fake_run_single_class(captured: dict, info: dict | None, *, fail_from_config: Exception | None = None):
    class FakeRun:
        def __init__(self, cfg):
            self.cfg = cfg
            self.hooks = []

        def add_hook(self, hook):
            self.hooks.append(hook)

        def run(self):
            for hook in self.hooks:
                if info is not None:
                    hook.on_instance_completed(result=SimpleNamespace(info=info))

    class FakeRunSingle:
        @classmethod
        def from_config(cls, cfg):
            if fail_from_config is not None:
                raise fail_from_config
            captured["cfg"] = cfg
            return FakeRun(cfg)

    return FakeRunSingle


def test_runner_success_applies_patch_and_returns_stats(tmp_path, monkeypatch):
    patch_text = make_patch(tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "hello.txt").write_text("old\n", encoding="utf-8")

    cfg = base_config("openai/gpt-4o")
    captured: dict = {}
    scratch_calls: list = []

    def fake_make_scratch_repo(workspace, dest):
        scratch_calls.append((Path(workspace), Path(dest)))
        Path(dest).mkdir(parents=True, exist_ok=True)
        return Path(dest)

    info = {
        "model_stats": {"instance_cost": 0.25, "api_calls": 3},
        "submission": patch_text,
        "exit_status": "submitted",
    }
    fake_cls = _fake_run_single_class(captured, info)

    original_run_single = runner_mod.RunSingle
    with monkeypatch.context() as m:
        m.setattr(runner_mod, "RunSingle", fake_cls)
        m.setattr(runner_mod, "make_scratch_repo", fake_make_scratch_repo)
        runner = SWEAgentSubtaskRunner(cfg)
        result = runner.run(
            _task(),
            workspace=ws,
            feedback="previous attempt failed: assertion",
            attempt=2,
            role="worker",
            model="openai/gpt-4o-mini",
        )
        assert runner_mod.RunSingle is fake_cls

    # monkeypatch restored cleanly
    assert runner_mod.RunSingle is not fake_cls
    assert runner_mod.RunSingle is original_run_single
    assert runner_mod.make_scratch_repo is make_scratch_repo

    assert result == SubtaskRunResult(
        cost_usd=0.25,
        calls=3,
        model="openai/gpt-4o-mini",
        patch=patch_text,
        exit_status="submitted",
        error=None,
    )
    assert (ws / "hello.txt").read_text(encoding="utf-8") == "new\n"

    run_dir = ws / ".prism" / "runs" / "t1-attempt2"
    assert scratch_calls == [(ws, run_dir / "repo")]
    assert (run_dir / "repo").is_dir()

    sent = captured["cfg"]
    assert sent is not cfg
    assert sent.agent.model.name == "openai/gpt-4o-mini"
    assert isinstance(sent.env.repo, LocalRepoConfig)
    assert Path(sent.env.repo.path) == run_dir / "repo"
    assert sent.env.repo.base_commit == "HEAD"
    assert isinstance(sent.problem_statement, TextProblemStatement)
    assert sent.problem_statement.id == "prism-t1-a2"
    assert "PRISM subtask t1: Fix greeting" in sent.problem_statement.text
    assert "Change old to new in hello.txt" in sent.problem_statement.text
    assert "previous attempt failed: assertion" in sent.problem_statement.text
    assert Path(sent.output_dir) == run_dir / "sweagent"
    assert sent.actions.open_pr is False
    assert sent.actions.apply_patch_locally is False

    # base config was not mutated
    assert cfg.env.repo is None
    assert cfg.agent.model.name == "openai/gpt-4o"


def test_runner_without_model_override_reports_config_model(tmp_path, monkeypatch):
    patch_text = make_patch(tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "hello.txt").write_text("old\n", encoding="utf-8")

    cfg = base_config("openai/gpt-4o")
    captured: dict = {}
    info = {"model_stats": {"instance_cost": 0.1, "api_calls": 2}, "submission": patch_text, "exit_status": "submitted"}

    def fake_make_scratch_repo(workspace, dest):
        Path(dest).mkdir(parents=True, exist_ok=True)
        return Path(dest)

    monkeypatch.setattr(runner_mod, "RunSingle", _fake_run_single_class(captured, info))
    monkeypatch.setattr(runner_mod, "make_scratch_repo", fake_make_scratch_repo)
    result = SWEAgentSubtaskRunner(cfg).run(_task(), workspace=ws, feedback=None, attempt=1, role="worker")
    assert result.model == "openai/gpt-4o"
    assert result.cost_usd == pytest.approx(0.1)
    assert result.calls == 2
    assert result.error is None
    assert (ws / "hello.txt").read_text(encoding="utf-8") == "new\n"


def test_runner_exception_path_returns_error(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = base_config("openai/gpt-4o")

    def fake_make_scratch_repo(workspace, dest):
        Path(dest).mkdir(parents=True, exist_ok=True)
        return Path(dest)

    fake_cls = _fake_run_single_class({}, None, fail_from_config=RuntimeError("boom"))
    monkeypatch.setattr(runner_mod, "RunSingle", fake_cls)
    monkeypatch.setattr(runner_mod, "make_scratch_repo", fake_make_scratch_repo)

    result = SWEAgentSubtaskRunner(cfg).run(
        _task(), workspace=ws, feedback=None, attempt=1, role="worker", model="openai/gpt-4o-mini"
    )
    assert result == SubtaskRunResult(model="openai/gpt-4o-mini", error="RuntimeError: boom")


def test_runner_no_result_returns_error(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = base_config("openai/gpt-4o")

    def fake_make_scratch_repo(workspace, dest):
        Path(dest).mkdir(parents=True, exist_ok=True)
        return Path(dest)

    fake_cls = _fake_run_single_class({}, None)
    monkeypatch.setattr(runner_mod, "RunSingle", fake_cls)
    monkeypatch.setattr(runner_mod, "make_scratch_repo", fake_make_scratch_repo)

    result = SWEAgentSubtaskRunner(cfg).run(_task(), workspace=ws, feedback=None, attempt=1, role="worker")
    assert result.error == "SWE-agent returned no result"


def test_runner_patch_apply_failure_returns_error(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "hello.txt").write_text("old\n", encoding="utf-8")
    cfg = base_config("openai/gpt-4o")

    def fake_make_scratch_repo(workspace, dest):
        Path(dest).mkdir(parents=True, exist_ok=True)
        return Path(dest)

    info = {
        "model_stats": {"instance_cost": 0.5, "api_calls": 4},
        "submission": "not a valid patch\n",
        "exit_status": "submitted",
    }
    monkeypatch.setattr(runner_mod, "RunSingle", _fake_run_single_class({}, info))
    monkeypatch.setattr(runner_mod, "make_scratch_repo", fake_make_scratch_repo)

    result = SWEAgentSubtaskRunner(cfg).run(_task(), workspace=ws, feedback=None, attempt=1, role="worker")
    assert result.cost_usd == pytest.approx(0.5)
    assert result.calls == 4
    assert result.model == "openai/gpt-4o"
    assert result.patch == "not a valid patch\n"
    assert result.exit_status == "submitted"
    assert result.error is not None and result.error.startswith("patch apply failed:")
    assert (ws / "hello.txt").read_text(encoding="utf-8") == "old\n"
