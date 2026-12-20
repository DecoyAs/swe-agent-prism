"""Live model bridge for the PRISM orchestration benchmark.

The benchmark exercises the grafted orchestration modules
(``sweagent.prism.loop`` / ``plan`` / ``verify`` / ``timeline``) with a live
worker.  SWE-agent's own ``RunSingle`` loop needs a Linux/Docker runtime that
is not available on this Windows host, so the worker/planner are the OpenCode
CLI (``opencode run --standalone --format json --auto``) using free models.

Secrets: the OpenCode API key is read by ``run_eval.py`` from a file outside the
repository and passed only through the subprocess environment. It is never
written into the workspace, logs or metrics.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from sweagent.prism.models import PlannerResult, PlanTask, SubtaskRunResult
from sweagent.prism.plan import load_plan, ready_tasks
from sweagent.prism.prompts import PLANNER_SYSTEM, worker_problem_statement

WORKER_FOOTER = (
    "You are working inside the git repository at the current directory. "
    "Tests are read-only: never modify files under tests/ or conftest.py. "
    "Do not commit. Run relevant tests, then reply with a brief summary."
)

PLANNER_FOOTER = (
    "You may inspect the repository in the current directory to ground the plan in real "
    "file paths (read-only; do not modify files). Subtasks should be independently "
    "verifiable increments where possible, with disjoint owned globs covering the files "
    "to edit and dependencies listed in depends_on. Your FINAL message must contain ONLY "
    "the JSON object and nothing else (no prose, no code fences)."
)


def short_model(name: str) -> str:
    name = (name or "").strip()
    if name.startswith("opencode/"):
        return name.split("/", 1)[1]
    return name


def _kill_tree(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
    else:
        try:
            os.kill(pid, 9)
        except OSError:
            pass


def parse_events(text: str) -> dict:
    steps: list[dict] = []
    texts: list[str] = []
    errors: list[str] = []
    tool_uses = 0
    non_json = 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if not line.startswith("{"):
            non_json += 1
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            non_json += 1
            continue
        typ = ev.get("type")
        part = ev.get("part") or {}
        if typ == "step_finish":
            tok = part.get("tokens") or {}
            cache = tok.get("cache") or {}
            steps.append(
                {
                    "reason": part.get("reason"),
                    "cost": float(part.get("cost") or 0.0),
                    "input": int(tok.get("input") or 0),
                    "output": int(tok.get("output") or 0),
                    "reasoning": int(tok.get("reasoning") or 0),
                    "cache_read": int(cache.get("read") or 0),
                    "cache_write": int(cache.get("write") or 0),
                }
            )
        elif typ == "text":
            texts.append(str(part.get("text") or ""))
        elif typ == "tool_use":
            tool_uses += 1
        elif typ in ("error", "session_error"):
            errors.append(json.dumps(ev, ensure_ascii=False)[:800])

    def total(key: str) -> int:
        return sum(s[key] for s in steps)

    tokens = {
        "input": total("input"),
        "output": total("output"),
        "reasoning": total("reasoning"),
        "cache_read": total("cache_read"),
        "cache_write": total("cache_write"),
    }
    tokens["in_total"] = tokens["input"] + tokens["cache_read"] + tokens["cache_write"]
    tokens["out_total"] = tokens["output"] + tokens["reasoning"]
    return {
        "steps": len(steps),
        "texts": texts,
        "tool_uses": tool_uses,
        "errors": errors,
        "cost_usd": sum(s["cost"] for s in steps),
        "tokens": tokens,
        "stop_reasons": [s["reason"] for s in steps],
        "tail": text[-600:],
    }


def run_opencode(
    *,
    cli: Path,
    prompt: str,
    cwd: Path,
    model: str,
    log_path: Path,
    timeout: int,
    env: dict[str, str],
) -> dict:
    model_ref = model if "/" in model else f"opencode/{model}"
    cmd = [str(cli), "run", "--standalone", "--auto", "--format", "json", "-m", model_ref, prompt]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    timed_out = False
    with open(log_path, "w", encoding="utf-8", newline="\n") as logf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        try:
            out, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(proc.pid)
            try:
                out, _ = proc.communicate(timeout=20)
            except Exception:
                out = ""
        logf.write(out or "")
    parsed = parse_events(out or "")
    parsed["exit"] = proc.returncode
    parsed["timed_out"] = timed_out
    parsed["elapsed_s"] = round(time.time() - started, 2)
    parsed["model_ref"] = model_ref
    return parsed


def _last_task_id(workspace: Path) -> str | None:
    plan = load_plan(workspace)
    state = {task.id: "pending" for task in plan.tasks}
    order: list[str] = []
    while True:
        ready = ready_tasks(plan, state)
        if not ready:
            break
        task = ready[0]
        state[task.id] = "done"
        order.append(task.id)
    return order[-1] if order else None


class OpenCodeCliRunner:
    """PRISM ``SubtaskRunner`` backed by the live OpenCode CLI agent."""

    def __init__(
        self,
        *,
        cli: Path,
        api_key: str,
        venv_dir: Path,
        heldout_files: list[Path],
        metrics,
        log_dir: Path,
        timeout: int = 420,
        baseline: bool = False,
    ):
        self.cli = Path(cli)
        self.api_key = api_key
        self.venv_dir = Path(venv_dir)
        self.heldout_files = [Path(p) for p in heldout_files]
        self.metrics = metrics
        self.log_dir = Path(log_dir)
        self.timeout = int(timeout)
        self.baseline = bool(baseline)

    def _env(self, workspace: Path) -> dict[str, str]:
        env = os.environ.copy()
        env["OPENCODE_API_KEY"] = self.api_key
        env["PYTHONPATH"] = str(Path(workspace) / "src") + os.pathsep + env.get("PYTHONPATH", "")
        env["VIRTUAL_ENV"] = str(self.venv_dir)
        scripts = str(self.venv_dir / ("Scripts" if os.name == "nt" else "bin"))
        env["PATH"] = scripts + os.pathsep + env.get("PATH", "")
        env["PYTHONIOENCODING"] = "utf-8"
        return env

    def _stash(self, workspace: Path) -> tuple[Path, bool, bytes | None]:
        stash = Path(tempfile.mkdtemp(prefix="prism-hide-"))
        prism = workspace / ".prism"
        moved = False
        if prism.exists():
            shutil.move(str(prism), str(stash / ".prism"))
            moved = True
        plan_bytes = None
        plan_file = workspace / "PLAN.md"
        if plan_file.exists():
            plan_bytes = plan_file.read_bytes()
            plan_file.unlink()
        return stash, moved, plan_bytes

    def _restore(
        self,
        workspace: Path,
        stash: Path,
        moved: bool,
        plan_bytes: bytes | None,
        scope_task_id: str | None,
    ) -> None:
        prism = workspace / ".prism"
        if prism.exists():
            shutil.rmtree(prism, ignore_errors=True)  # discard anything the worker created
        if moved:
            shutil.move(str(stash / ".prism"), str(prism))
        if plan_bytes is not None:
            (workspace / "PLAN.md").write_bytes(plan_bytes)
        prism.mkdir(parents=True, exist_ok=True)
        heldout = prism / "heldout"
        if heldout.exists():
            shutil.rmtree(heldout)
        dest_root = heldout if scope_task_id is None else heldout / scope_task_id
        dest_root.mkdir(parents=True, exist_ok=True)
        for source in self.heldout_files:
            shutil.copyfile(source, dest_root / source.name)
        shutil.rmtree(stash, ignore_errors=True)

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
        ws = Path(workspace).resolve()
        model_name = short_model(model) or "deepseek-v4.1-flash-free"
        label = f"{task.id}-a{attempt}"
        if self.baseline:
            prompt = (
                "You are working inside the git repository at the current directory. "
                "Tests are read-only: never modify files under tests/ or conftest.py. "
                "Do not commit.\n\n"
                f"Task:\n{task.goal}\n\n"
                "Implement the task in the repository. Run relevant tests, then reply with a brief summary."
            )
            if feedback:
                prompt += (
                    "\n\nPrevious attempt failed:\n"
                    + feedback[-2000:]
                    + "\n\nFix it."
                )
        else:
            prompt = worker_problem_statement(task, feedback=feedback) + "\n\n" + WORKER_FOOTER

        scope = _last_task_id(ws) if (ws / "PLAN.md").exists() and not self.baseline else None
        stash, moved, plan_bytes = self._stash(ws)
        log_path = self.log_dir / f"{label}.jsonl"
        try:
            parsed = run_opencode(
                cli=self.cli,
                prompt=prompt,
                cwd=ws,
                model=model_name,
                log_path=log_path,
                timeout=self.timeout,
                env=self._env(ws),
            )
        finally:
            self._restore(ws, stash, moved, plan_bytes, scope)

        error: str | None = None
        if parsed["timed_out"]:
            error = f"timeout after {self.timeout}s"
        elif parsed["exit"] != 0:
            detail = "; ".join(parsed["errors"]) or parsed["tail"]
            error = f"opencode exited {parsed['exit']}: {detail[-400:]}"
        elif parsed["steps"] == 0:
            error = f"opencode produced no model steps: {parsed['tail'][-400:]}"

        self.metrics.record(
            "worker",
            subtask=task.id,
            title=task.title,
            attempt=attempt + 1,
            role=role,
            model=f"opencode/{model_name}",
            feedback=bool(feedback),
            prompt_chars=len(prompt),
            elapsed_s=parsed["elapsed_s"],
            exit=parsed["exit"],
            timed_out=parsed["timed_out"],
            steps=parsed["steps"],
            tool_uses=parsed["tool_uses"],
            tokens=parsed["tokens"],
            cost_usd=parsed["cost_usd"],
            error=error,
            log=str(log_path.relative_to(self.log_dir.parent)),
            final_text=(parsed["texts"][-1][-800:] if parsed["texts"] else ""),
        )
        return SubtaskRunResult(
            cost_usd=float(parsed["cost_usd"]),
            calls=int(parsed["steps"]),
            model=f"opencode/{model_name}",
            exit_status="timeout" if parsed["timed_out"] else str(parsed["exit"]),
            error=error,
        )


class OpenCodePlanner:
    """Callable planner: OpenCode CLI agent in a scratch copy, JSON plan back."""

    def __init__(
        self,
        *,
        cli: Path,
        api_key: str,
        cwd: Path,
        model: str,
        log_path: Path,
        timeout: int = 300,
        metrics=None,
        venv_dir: Path | None = None,
    ):
        self.cli = Path(cli)
        self.api_key = api_key
        self.cwd = Path(cwd)
        self.model = short_model(model)
        self.log_path = Path(log_path)
        self.timeout = int(timeout)
        self.metrics = metrics
        self.venv_dir = Path(venv_dir) if venv_dir else None

    def __call__(self, task: str) -> PlannerResult:
        prompt = PLANNER_SYSTEM + "\n\n" + PLANNER_FOOTER + "\n\nTask:\n" + task
        env = os.environ.copy()
        env["OPENCODE_API_KEY"] = self.api_key
        env["PYTHONIOENCODING"] = "utf-8"
        if self.venv_dir is not None:
            env["VIRTUAL_ENV"] = str(self.venv_dir)
            scripts = str(self.venv_dir / ("Scripts" if os.name == "nt" else "bin"))
            env["PATH"] = scripts + os.pathsep + env.get("PATH", "")
        parsed = run_opencode(
            cli=self.cli,
            prompt=prompt,
            cwd=self.cwd,
            model=self.model,
            log_path=self.log_path,
            timeout=self.timeout,
            env=env,
        )
        text = parsed["texts"][-1] if parsed["texts"] else ""
        for candidate in reversed(parsed["texts"]):
            if '"tasks"' in candidate:
                text = candidate
                break
        error = None
        if parsed["timed_out"]:
            error = f"timeout after {self.timeout}s"
        elif parsed["exit"] != 0:
            error = f"opencode exited {parsed['exit']}: {'; '.join(parsed['errors']) or parsed['tail'][-400:]}"
        if self.metrics is not None:
            self.metrics.record(
                "planner",
                model=f"opencode/{self.model}",
                elapsed_s=parsed["elapsed_s"],
                exit=parsed["exit"],
                timed_out=parsed["timed_out"],
                steps=parsed["steps"],
                tool_uses=parsed["tool_uses"],
                tokens=parsed["tokens"],
                cost_usd=parsed["cost_usd"],
                error=error,
                log=str(self.log_path),
                final_text=text[-1500:],
            )
        if error:
            # Return an unparseable text so generate_plan records the failed node.
            return PlannerResult(text="", cost_usd=float(parsed["cost_usd"]), calls=int(parsed["steps"]))
        return PlannerResult(text=text, cost_usd=float(parsed["cost_usd"]), calls=int(parsed["steps"]))
