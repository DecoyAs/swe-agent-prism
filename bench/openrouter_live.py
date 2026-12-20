"""OpenRouter live model bridge for the PRISM orchestration benchmark.

Mirrors ``bench/live.py`` (same ``SubtaskRunner`` / ``Planner`` interfaces,
same ``.prism`` / ``PLAN.md`` isolation, same ``metrics.jsonl`` schema), but
speaks OpenRouter's OpenAI-compatible ``/chat/completions`` API directly using
stdlib ``urllib.request`` instead of spawning ``opencode-cli.exe``.

Secrets: ``OPENROUTER_API_KEY`` is read only from the environment and is never
written to files, logs, metrics, or result summaries.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from sweagent.prism.models import PlannerResult, PlanTask, SubtaskRunResult
from sweagent.prism.plan import load_plan, ready_tasks
from sweagent.prism.prompts import PLANNER_SYSTEM, worker_problem_statement

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"

IGNORE_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", ".prism", ".mypy_cache", ".ruff_cache", ".hypothesis"}

WORKER_FOOTER = (
    "You are working inside the repository at the current directory. "
    "Tests are read-only: never modify files under tests/ or conftest.py. "
    "Do not commit. Inspect the relevant code, make minimal targeted edits, "
    "run relevant tests with run_command, then reply with a brief summary."
)

PLANNER_FOOTER = (
    "You may inspect the repository in the current directory with read-only tools "
    "(list_files, search_text, read_file) to ground the plan in real file paths. "
    "Subtasks should be independently verifiable increments where possible (1 to 3 "
    "subtasks is ideal; prefer 1 or 2 for cohesive changes), with disjoint owned "
    "globs covering the files to edit and dependencies listed in depends_on. "
    "Your FINAL message must contain ONLY the JSON object and nothing else "
    "(no prose, no code fences)."
)

READ_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files inside the repository (relative paths).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative subdirectory (default '.')."},
                    "limit": {"type": "integer", "description": "Max entries to return (default 200)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_text",
            "description": "Regex or substring search across text files in the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern to search for."},
                    "path": {"type": "string", "description": "Relative directory or file (default '.')."},
                    "limit": {"type": "integer", "description": "Max matching lines (default 60)."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a numbered slice of a UTF-8 text file relative to the repo root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line (default 400)."},
                },
                "required": ["path"],
            },
        },
    },
]

WORKER_TOOLS = READ_TOOLS + [
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact unique substring in a file relative to the repo root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old": {"type": "string", "description": "Exact existing text to replace."},
                    "new": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old", "new"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a UTF-8 file relative to the repo root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in the repository root with the task virtualenv active (e.g. pytest).",
            "parameters": {
                "type": "object",
                "properties": {
                    "cmd": {"type": "string"},
                },
                "required": ["cmd"],
            },
        },
    },
]


def fetch_model_rates(model_id: str) -> tuple[float, float]:
    """Return (prompt_usd_per_token, completion_usd_per_token) from OpenRouter."""
    try:
        req = urllib.request.Request(OPENROUTER_MODELS_URL, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))["data"]
        for item in data:
            if item.get("id") == model_id:
                pricing = item.get("pricing") or {}
                return float(pricing.get("prompt", 0.0) or 0.0), float(pricing.get("completion", 0.0) or 0.0)
    except Exception:
        pass
    return 0.0, 0.0


def _resolve_inside(root: Path, rel: str) -> Path:
    root_res = root.resolve()
    target = (root_res / (rel or ".")).resolve()
    if target != root_res and root_res not in target.parents:
        raise ValueError(f"path escapes workspace: {rel}")
    parts = target.relative_to(root_res).parts
    if parts and parts[0] == ".prism":
        raise ValueError("access to .prism/ is denied")
    return target


def _is_test_path(root: Path, target: Path) -> bool:
    rel = target.relative_to(root.resolve()).as_posix()
    return rel.startswith("tests/") or rel == "conftest.py" or rel.endswith("/conftest.py")


def _execute_tool(name: str, args: dict, ws: Path, env: dict[str, str], allow_write: bool) -> str:
    try:
        if name == "list_files":
            base = _resolve_inside(ws, str(args.get("path") or "."))
            limit = max(1, min(500, int(args.get("limit") or 200)))
            out: list[str] = []
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS)
                for fn in sorted(filenames):
                    if fn.endswith((".pyc", ".pyo")):
                        continue
                    rel = (Path(dirpath) / fn).relative_to(ws.resolve()).as_posix()
                    out.append(rel)
                    if len(out) >= limit:
                        out.append(f"... (truncated at {limit} files)")
                        return "\n".join(out)
            return "\n".join(out) or "(empty)"

        if name == "search_text":
            pattern = str(args.get("pattern") or "")
            if not pattern:
                return "ERROR: pattern is required"
            base = _resolve_inside(ws, str(args.get("path") or "."))
            limit = max(1, min(200, int(args.get("limit") or 60)))
            try:
                rx = re.compile(pattern)
            except re.error:
                rx = re.compile(re.escape(pattern))
            hits: list[str] = []
            files = [base] if base.is_file() else None
            if files is None:
                files = []
                for dirpath, dirnames, filenames in os.walk(base):
                    dirnames[:] = sorted(d for d in dirnames if d not in IGNORE_DIRS)
                    for fn in sorted(filenames):
                        if fn.endswith((".pyc", ".pyo", ".png", ".jpg", ".gif", ".ico", ".whl")):
                            continue
                        files.append(Path(dirpath) / fn)
            for fp in files:
                try:
                    raw = fp.read_bytes()
                    if b"\x00" in raw or len(raw) > 512_000:
                        continue
                    text = raw.decode("utf-8", errors="replace")
                except OSError:
                    continue
                rel = fp.relative_to(ws.resolve()).as_posix()
                for idx, line in enumerate(text.splitlines(), start=1):
                    if rx.search(line):
                        hits.append(f"{rel}:{idx}: {line[:220]}")
                        if len(hits) >= limit:
                            hits.append(f"... (truncated at {limit} matches)")
                            return "\n".join(hits)
            return "\n".join(hits) or "(no matches)"

        if name == "read_file":
            fp = _resolve_inside(ws, str(args.get("path") or ""))
            if not fp.is_file():
                return f"ERROR: file not found: {args.get('path')}"
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
            start = max(1, int(args.get("start_line") or 1))
            end = min(len(lines), int(args.get("end_line") or min(len(lines), start + 399)))
            if end < start:
                return f"(empty slice; file has {len(lines)} lines)"
            body = "\n".join(f"{i}: {lines[i - 1]}" for i in range(start, end + 1))
            if len(body) > 24_000:
                body = body[:24_000] + "\n...[truncated]"
            return f"({len(lines)} total lines)\n{body}"

        if not allow_write:
            return f"ERROR: tool {name} is disabled in planner mode"

        if name == "edit_file":
            fp = _resolve_inside(ws, str(args.get("path") or ""))
            if _is_test_path(ws, fp):
                return "ERROR: test files are read-only"
            if not fp.is_file():
                return f"ERROR: file not found: {args.get('path')}"
            old = str(args.get("old") or "")
            new = str(args.get("new") if args.get("new") is not None else "")
            if not old:
                return "ERROR: old text must be non-empty"
            text = fp.read_text(encoding="utf-8", errors="replace")
            count = text.count(old)
            if count == 0:
                return "ERROR: old text not found in file"
            if count > 1:
                return f"ERROR: old text matched {count} times; provide more surrounding context"
            fp.write_text(text.replace(old, new, 1), encoding="utf-8", newline="\n")
            return f"OK: edited {args.get('path')} ({len(old)} -> {len(new)} chars)"

        if name == "write_file":
            fp = _resolve_inside(ws, str(args.get("path") or ""))
            if _is_test_path(ws, fp):
                return "ERROR: test files are read-only"
            content = str(args.get("content") if args.get("content") is not None else "")
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8", newline="\n")
            return f"OK: wrote {len(content)} chars to {args.get('path')}"

        if name == "run_command":
            cmd = str(args.get("cmd") or "").strip()
            if not cmd:
                return "ERROR: cmd is required"
            if re.search(r"\bgit\s+commit\b", cmd):
                return "ERROR: git commit is not allowed"
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(ws),
                    env=env,
                    shell=True,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=90,
                    stdin=subprocess.DEVNULL,
                )
                out = (proc.stdout or "") + (proc.stderr or "")
                if len(out) > 8_000:
                    out = out[:2_000] + "\n...[truncated]...\n" + out[-6_000:]
                return f"exit={proc.returncode}\n{out}"
            except subprocess.TimeoutExpired:
                return "ERROR: command timed out after 90s"

        return f"ERROR: unknown tool {name}"
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: {type(exc).__name__}: {exc}"


def _chat_completion(
    *,
    api_key: str,
    model: str,
    messages: list[dict],
    tools: list[dict],
    timeout: int = 120,
    max_retries: int = 5,
) -> dict:
    payload: dict = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": 8192,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "HTTP-Referer": "https://github.com/DecoyAs/prism",
        "X-Title": "PRISM-bench",
    }
    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(OPENROUTER_URL, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
            last_err = RuntimeError(f"OpenRouter HTTP {exc.code}: {err_body}")
            if (
                exc.code in (429, 500, 502, 503, 504)
                or (exc.code == 402 and "in_flight_budget_exhausted" in err_body)
            ) and attempt < max_retries - 1:
                retry_after = exc.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else min(20.0, 2.0 * (2 ** attempt))
                time.sleep(delay)
                continue
            raise last_err from exc
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(min(15.0, 1.5 * (2 ** attempt)))
                continue
            raise
    raise last_err or RuntimeError("OpenRouter request failed")


def _accumulate_usage(usage: dict, rates: tuple[float, float], totals: dict) -> float:
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    p_det = usage.get("prompt_tokens_details") or {}
    c_det = usage.get("completion_tokens_details") or {}
    cached = int(p_det.get("cached_tokens") or 0)
    reasoning = int(c_det.get("reasoning_tokens") or 0)
    raw_cost = usage.get("cost")
    if isinstance(raw_cost, (int, float)):
        cost = float(raw_cost)
    else:
        cost = prompt * rates[0] + completion * rates[1]
    totals["input"] += max(0, prompt - cached)
    totals["output"] += max(0, completion - reasoning)
    totals["reasoning"] += reasoning
    totals["cache_read"] += cached
    totals["in_total"] += prompt
    totals["out_total"] += completion
    return cost


def _run_agent_loop(
    *,
    api_key: str,
    model: str,
    rates: tuple[float, float],
    prompt: str,
    cwd: Path,
    env: dict[str, str],
    tools: list[dict],
    allow_write: bool,
    log_path: Path,
    max_steps: int,
    timeout: int,
) -> dict:
    messages: list[dict] = [{"role": "user", "content": prompt}]
    tokens = {
        "input": 0,
        "output": 0,
        "reasoning": 0,
        "cache_read": 0,
        "cache_write": 0,
        "in_total": 0,
        "out_total": 0,
    }
    cost_usd = 0.0
    steps = 0
    tool_uses = 0
    texts: list[str] = []
    error: str | None = None
    timed_out = False
    started = time.time()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8", newline="\n") as logf:
        for _step in range(1, max_steps + 1):
            if time.time() - started > timeout:
                timed_out = True
                error = f"timeout after {timeout}s"
                break
            try:
                resp = _chat_completion(
                    api_key=api_key,
                    model=model,
                    messages=messages,
                    tools=tools,
                    timeout=min(120, max(20, int(timeout - (time.time() - started)) + 10)),
                )
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
                logf.write(json.dumps({"type": "error", "error": error}) + "\n")
                break
            steps += 1
            step_cost = _accumulate_usage(resp.get("usage") or {}, rates, tokens)
            cost_usd += step_cost
            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                texts.append(content)
            tcalls = msg.get("tool_calls") or []
            assistant_entry: dict = {"role": "assistant", "content": content}
            if tcalls:
                assistant_entry["tool_calls"] = tcalls
            messages.append(assistant_entry)
            logf.write(
                json.dumps(
                    {
                        "type": "step",
                        "step": steps,
                        "cost": step_cost,
                        "usage": resp.get("usage") or {},
                        "tool_calls": [tc.get("function", {}).get("name") for tc in tcalls],
                        "text_len": len(content or ""),
                    }
                )
                + "\n"
            )
            logf.flush()
            if not tcalls:
                break
            for tc in tcalls:
                tool_uses += 1
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    targs = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else {}
                    if not isinstance(targs, dict):
                        targs = {}
                except json.JSONDecodeError as exc:
                    result = f"ERROR: invalid JSON arguments: {exc}"
                else:
                    result = _execute_tool(tname, targs, cwd, env, allow_write=allow_write)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id") or f"call_{tool_uses}",
                        "content": result,
                    }
                )
                logf.write(
                    json.dumps({"type": "tool", "name": tname, "args": raw_args[:300], "result_len": len(result)})
                    + "\n"
                )
        else:
            error = f"reached max_steps ({max_steps})"
    return {
        "steps": steps,
        "tool_uses": tool_uses,
        "texts": texts,
        "tokens": tokens,
        "cost_usd": cost_usd,
        "elapsed_s": round(time.time() - started, 2),
        "timed_out": timed_out,
        "error": error,
        "exit": 0 if error is None else 1,
    }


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


class OpenRouterRunner:
    """PRISM ``SubtaskRunner`` backed by OpenRouter tool-calling API."""

    def __init__(
        self,
        *,
        api_key: str,
        venv_dir: Path,
        heldout_files: list[Path],
        metrics,
        log_dir: Path,
        model_rates: dict[str, tuple[float, float]],
        default_model: str = "deepseek/deepseek-v4.1-flash",
        timeout: int = 420,
        max_steps: int = 35,
        baseline: bool = False,
    ):
        self.api_key = api_key
        self.venv_dir = Path(venv_dir)
        self.heldout_files = [Path(p) for p in heldout_files]
        self.metrics = metrics
        self.log_dir = Path(log_dir)
        self.model_rates = model_rates
        self.default_model = default_model
        self.timeout = int(timeout)
        self.max_steps = int(max_steps)
        self.baseline = bool(baseline)

    def _env(self, workspace: Path) -> dict[str, str]:
        env = os.environ.copy()
        env.pop("OPENROUTER_API_KEY", None)  # never expose API key to shell commands
        env.pop("ANTHROPIC_AUTH_TOKEN", None)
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
            shutil.rmtree(prism, ignore_errors=True)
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
        model_id = (model or "").strip() or self.default_model
        rates = self.model_rates.get(model_id, (0.0, 0.0))
        label = f"{task.id}-a{attempt}"
        if self.baseline:
            prompt = (
                "You are working inside the repository at the current directory. "
                "Tests are read-only: never modify files under tests/ or conftest.py. "
                "Do not commit.\n\n"
                f"Task:\n{task.goal}\n\n"
                "Inspect the relevant code, make minimal targeted edits, run relevant tests "
                "with run_command, then reply with a brief summary."
            )
            if feedback:
                prompt += "\n\nPrevious attempt failed:\n" + feedback[-2000:] + "\n\nFix it."
        else:
            prompt = worker_problem_statement(task, feedback=feedback) + "\n\n" + WORKER_FOOTER

        scope = _last_task_id(ws) if (ws / "PLAN.md").exists() and not self.baseline else None
        stash, moved, plan_bytes = self._stash(ws)
        log_path = self.log_dir / f"{label}.jsonl"
        try:
            parsed = _run_agent_loop(
                api_key=self.api_key,
                model=model_id,
                rates=rates,
                prompt=prompt,
                cwd=ws,
                env=self._env(ws),
                tools=WORKER_TOOLS,
                allow_write=True,
                log_path=log_path,
                max_steps=self.max_steps,
                timeout=self.timeout,
            )
        finally:
            self._restore(ws, stash, moved, plan_bytes, scope)

        self.metrics.record(
            "worker",
            subtask=task.id,
            title=task.title,
            attempt=attempt + 1,
            role=role,
            model=f"openrouter/{model_id}",
            feedback=bool(feedback),
            prompt_chars=len(prompt),
            elapsed_s=parsed["elapsed_s"],
            exit=parsed["exit"],
            timed_out=parsed["timed_out"],
            steps=parsed["steps"],
            tool_uses=parsed["tool_uses"],
            tokens=parsed["tokens"],
            cost_usd=round(parsed["cost_usd"], 6),
            error=parsed["error"],
            log=str(log_path.relative_to(self.log_dir.parent)),
            final_text=(parsed["texts"][-1][-800:] if parsed["texts"] else ""),
        )
        return SubtaskRunResult(
            cost_usd=float(parsed["cost_usd"]),
            calls=int(parsed["steps"]),
            model=f"openrouter/{model_id}",
            exit_status="timeout" if parsed["timed_out"] else ("0" if not parsed["error"] else "1"),
            error=parsed["error"],
        )


class OpenRouterPlanner:
    """Callable planner backed by OpenRouter with read-only repo tools."""

    def __init__(
        self,
        *,
        api_key: str,
        cwd: Path,
        model: str,
        rates: tuple[float, float],
        log_path: Path,
        timeout: int = 180,
        max_steps: int = 12,
        metrics=None,
    ):
        self.api_key = api_key
        self.cwd = Path(cwd)
        self.model = model
        self.rates = rates
        self.log_path = Path(log_path)
        self.timeout = int(timeout)
        self.max_steps = int(max_steps)
        self.metrics = metrics

    def __call__(self, task: str) -> PlannerResult:
        prompt = PLANNER_SYSTEM + "\n\n" + PLANNER_FOOTER + "\n\nTask:\n" + task
        env = {"PYTHONIOENCODING": "utf-8"}
        parsed = _run_agent_loop(
            api_key=self.api_key,
            model=self.model,
            rates=self.rates,
            prompt=prompt,
            cwd=self.cwd,
            env=env,
            tools=READ_TOOLS,
            allow_write=False,
            log_path=self.log_path,
            max_steps=self.max_steps,
            timeout=self.timeout,
        )
        text = parsed["texts"][-1] if parsed["texts"] else ""
        for candidate in reversed(parsed["texts"]):
            if '"tasks"' in candidate:
                text = candidate
                break
        if self.metrics is not None:
            self.metrics.record(
                "planner",
                model=f"openrouter/{self.model}",
                elapsed_s=parsed["elapsed_s"],
                exit=parsed["exit"],
                timed_out=parsed["timed_out"],
                steps=parsed["steps"],
                tool_uses=parsed["tool_uses"],
                tokens=parsed["tokens"],
                cost_usd=round(parsed["cost_usd"], 6),
                error=parsed["error"],
                log=str(self.log_path),
                final_text=text[-1500:],
            )
        if parsed["error"] and '"tasks"' not in text:
            return PlannerResult(text="", cost_usd=float(parsed["cost_usd"]), calls=int(parsed["steps"]))
        return PlannerResult(text=text, cost_usd=float(parsed["cost_usd"]), calls=int(parsed["steps"]))
