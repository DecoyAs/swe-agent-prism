# PRISM orchestration on SWE-agent

This repository is a snapshot of [SWE-agent](https://github.com/SWE-agent/SWE-agent)'s
working tree at commit `3ea751c` (v1.1.0, 2026-07-16) with **PRISM's
orchestration logic** grafted on as an additive package:
[`sweagent/prism/`](../sweagent/prism). Upstream git history is not bundled in
this snapshot; the `upstream` remote points at SWE-agent for reference.

SWE-agent stays the harness. Its agent loop, tools, environment, model layer and
parsing code are untouched. The only edit to upstream code is registering the
`prism` subcommand in [`sweagent/run/run.py`](../sweagent/run/run.py); this
README-level pointer and this document are the other upstream-file additions.

PRISM is the earlier stdlib-only harness by the same author
([DecoyAs/prism](https://github.com/DecoyAs/prism)). Only its orchestration
layer was ported here. The PRISM provider, egress/cost ledger, shadow-git
checkpoint store and tool executor were deliberately **not** ported (see
[What was left out](#what-was-left-out)).

## Quick start

```bash
# from this repository, Python 3.11 + uv
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"     # Windows: .venv\Scripts\python.exe

# offline: write a one-subtask PLAN.md without calling a model
sweagent prism plan --workspace ../myrepo --task "Fix the failing calculator tests" --single

# model-backed planning and running (needs a working SWE-agent environment, see below)
sweagent prism plan --workspace ../myrepo --task "Fix the failing calculator tests" \
  --swe-config config/default.yaml --agent.model.name <litellm-model>
sweagent prism run  --workspace ../myrepo --layer orchestrate \
  --swe-config config/default.yaml --agent.model.name <litellm-model>
sweagent prism status   --workspace ../myrepo --json
sweagent prism timeline --workspace ../myrepo
sweagent prism verify   --workspace ../myrepo --final
```

Unknown flags on `plan`/`run` are forwarded verbatim to SWE-agent's own config
loader (`BasicCLI`), so every SWE-agent YAML option or CLI override still works.
`--swe-config FILE` is the repeatable spelling for `--config FILE`.

### Commands

| Command | Purpose |
| --- | --- |
| `sweagent prism plan` | Ask the planner model for a JSON plan, validate it, write `PLAN.md`. `--single` writes a one-subtask plan offline. `--force` overwrites; `--planner-model` overrides the planner model. |
| `sweagent prism run` | Load `PLAN.md` and run it. `--layer single\|orchestrate`, `--rounds N`, or `--task "..."` to plan and run in one go (`--force` to overwrite an existing plan). |
| `sweagent prism status [--json]` | Plan, per-task state, head node, cost, calls, node count. |
| `sweagent prism timeline [--json]` | Print `.prism/nodes.jsonl` (one node per planner call, subtask attempt or final gate). |
| `sweagent prism verify` | Run a verification gate now: `--task-id t1`, `--final`, `--worker-model`. |

Exit code is `0` for success, `1` for a failed run/verification or bad request.

## How the graft works

```
sweagent prism plan/run
        │
        ▼
sweagent/prism/cli.py ──► sweagent_runner.py (RunSingleConfig via SWE-agent BasicCLI)
        │                       │
        │                       ├─ LiteLLMPlanner: plain chat call for planner
        │                       └─ SWEAgentSubtaskRunner.run():
        │                              make scratch git repo copy of workspace (no PLAN.md/.prism)
        │                              RunSingle.from_config(...).run()   ← SWE-agent's real loop
        │                              collect model_stats cost/calls + submission patch
        │                              git apply patch back onto the real workspace
        ▼
sweagent/prism/loop.py  orchestration: PLAN.md → subtasks → gate → feedback/escalation
        │
        ├─ verify.py   tiered oracle + held-out injection + receipts
        ├─ plan.py     PLAN.md parse/render/digest/validate/state/deps/globs
        └─ timeline.py append-only .prism/nodes.jsonl (cost/calls deltas)
```

Ported/modified modules:

| Module | Role |
| --- | --- |
| `models.py` | Dependency-free dataclasses: `Plan`, `PlanTask`, `Verification`, `Node`, `PlannerResult`, `SubtaskRunResult`. |
| `config.py` | Per-project settings at `.prism/project.json` (`ProjectConfig`). SWE-agent settings stay in its YAML files. |
| `files.py` | Workspace walk (`iter_files`) and in-memory snapshots for test-edit rollback. Ignores `.prism`, `.git`, `.venv`, caches. |
| `plan.py` | `PLAN.md` parser/renderer, digest, validation (disjoint owned globs, known deps, no cycles), task state (`.prism/plan.state.json`), `ready_tasks`, glob matching. |
| `prompts.py` | Planner system prompt and the worker problem statement (task, owned globs, `do_not_touch`, retry feedback). |
| `verify.py` | Oracle ladder: tier 0 unverified, tier 1 repo tests, tier 2 held-out tests. Reverts worker edits to test files before grading, injects held-out tests only at grade time, always cleans up. |
| `timeline.py` | Append-only node log at `.prism/nodes.jsonl`; ids `n1, n2, …`. |
| `loop.py` | `plan_from_json_text`, `single_task_plan`, `generate_plan`, `run_plan` (layers, dependency-ordered subtasks, rounds/escalation, gates, timeline). |
| `sweagent_runner.py` | Bridge to SWE-agent: config building, planner model, scratch repo, `git apply`, `SWEAgentSubtaskRunner`. |
| `cli.py` | `sweagent prism` argparse CLI. |

### Layers

* **`single`** — collapses the whole plan into one worker run (`t1`, title = plan
  title, owns `**`, goal lists every planned subtask). After its gate, every
  plan task is marked `done` or `failed`. Per-task held-out tests are all in
  scope because the gate is workspace-wide (`task_id=None`).
* **`orchestrate`** (default) — one SWE-agent run per subtask, picking the first
  ready pending task in plan order (all dependencies must be `done`). A failed
  subtask after all rounds stops the run and marks it `failed`.

### Rounds, feedback, escalation

Each subtask gets `rounds` attempts (project default: 2). Attempt 1 is
`worker` with `worker_model`; later attempts are `escalate` with
`escalate_model` (falling back to `worker_model`). An empty model string means
"use the model from the SWE-agent config".

After a successful harness run, the gate runs. On failure, the gate output
(including held-out failure output when tier 2 fails) is appended to the next
attempt's problem statement. If the harness itself errors (or raises), the
attempt is recorded as a `runner_error` node with whatever cost/calls it
reported and the error text becomes the next attempt's feedback. If attempts
run out, the task is marked `failed` and the run returns non-zero.

### Verification gates and receipts

`verify.py` reports the highest tier it actually reached, never more:

* **tier 0** — no test command configured → `UNVERIFIED` receipt, never "done".
* **tier 1** — the repository's own tests (worker edits to test paths and the
  held-out target are reverted first). `tests: pass` receipt.
* **tier 2** — held-out tests under `.prism/heldout`, injected into
  `tests/_heldout` (configurable) only during grading and deleted afterwards.
  Receipt starts with `verified: tier 2` and includes passed/failed counts,
  held-out test-function count, worker model and cost.

Held-out scoping:

```
.prism/heldout/test_*.py          # global: injected at every gate
.prism/heldout/<task-id>/**/*.py  # only for that subtask's gate and the final gate
```

Every subtask gate is followed by a **plan-final gate** (`final=True`) that
runs all held-out tests in scope on the finished workspace. A final-gate
failure fails the whole run even if every subtask passed.

### `PLAN.md` and project config

`PLAN.md` is a Markdown file in the workspace root (parser in `plan.py`;
`write_plan_md` renders it). `generate_plan` asks the planner for JSON shaped
like:

```json
{"title": "Fix calculator",
 "tasks": [{"id": "t1", "title": "Fix add", "goal": "Make add return a + b",
            "owns": ["app/add.py"], "do_not_touch": ["tests/**"], "depends_on": []}]}
```

Planner cost/calls are recorded as a `planner: <title>` node (or a `failed`
node if the output does not parse), so spend is never silently dropped.

Optional per-project settings live in `.prism/project.json` (unknown keys are
rejected):

| Key | Default | Meaning |
| --- | --- | --- |
| `test_cmd` | `[<python>, "-m", "pytest", "-q", "-p", "no:cacheprovider"]` | Gate command. A leading `python`/`python3`/`py` token is resolved to the current interpreter. |
| `test_paths` | `["tests/**"]` | Worker edits matching these are reverted before grading. |
| `heldout_dir` | `".prism/heldout"` | Where hidden tests live. |
| `heldout_target` | `"tests/_heldout"` | Where hidden tests are injected during grading. |
| `test_timeout` | `300` | Seconds per gate command. |
| `layer` | `"orchestrate"` | Default layer (`single` or `orchestrate`). |
| `rounds` | `2` | Attempts per subtask. |
| `worker_model` | `""` | Model name override for the first attempt. Empty = use the SWE-agent config model. |
| `escalate_model` | `""` | Model name override for retry attempts. Empty = fall back to `worker_model`. |

### Timeline and state files

All state lives under `<workspace>/.prism/` and never touches the repository's
own `.git`:

* `plan.state.json` — per-task status: `pending`, `in_progress`, `done`, `failed`.
* `nodes.jsonl` — append-only timeline. Each node has `id`, `ts`, `reason`,
  `status` (`planned`, `done`, `failed`, `runner_error`), `receipt`,
  `cost_delta`, `calls_delta`. Status, cost and call totals are derived from it.
* `project.json` — optional orchestration settings.
* `runs/<task>-attempt<N>/` — per-attempt scratch repo + SWE-agent output dir
  (created by `SWEAgentSubtaskRunner`).

Resuming with `run` skips tasks already marked `done`. A task left `failed`
(or `in_progress` from an interrupted run) is not automatically retried;
reset its state in `plan.state.json` to `pending` to retry it.

## What was left out

This graft intentionally contains only the orchestration logic. Not ported:

* PRISM's shadow-git checkpoint store and content-addressed checkpoints;
* PRISM's egress ledger, secret-path blocking and budget enforcement (model
  calls, retries and cost accounting are SWE-agent/litellm's; node costs are
  read from SWE-agent's `model_stats`);
* PRISM's tool layer and tool-level owned-glob **enforcement** (`owns` and
  `do_not_touch` are declarative only: they are written into `PLAN.md` and the
  worker prompt; test-file edits are still reverted by the gate, but the
  harness does not hard-block out-of-scope writes);
* PRISM's provider/cost-table implementation, mock provider and CLI `demo`.

## Tests and environment limits

The graft is verified by the PRISM suite under `tests/test_prism_*.py`:

```bash
.venv/Scripts/python.exe -m pytest -q tests/test_prism_*.py
```

* `test_prism_plan.py` — parser/renderer/validation/state/globs.
* `test_prism_verify.py` — tiers, held-out injection/scoping/cleanup, test-edit rollback, receipts (real pytest subprocesses).
* `test_prism_sweagent_runner.py` — config building, model overrides, planner, scratch repos, `git apply`, runner stats/patch flow (offline).
* `test_prism_timeline.py` — node log persistence, totals, malformed input.
* `test_prism_loop.py` — planning, both layers, dependency order, feedback/escalation, runner errors, final gate, resume/state, using a fake `SubtaskRunner` and real pytest gates.
* `test_prism_cli.py` — all subcommands, arg forwarding, JSON/status/timeline output, registration in `sweagent`.

**Running SWE-agent for real requires a Linux-style environment.** SWE-agent's
default deployment uses Docker and a bash shell; on a Windows host without
Docker, WSL or bash, its environment/agent loop cannot start. The runner
adapter is therefore tested by monkeypatching `RunSingle`/scratch-repo helpers
and the orchestration loop uses fake runners. The model-calling path
(`LiteLLMPlanner`, `SWEAgentSubtaskRunner` calling `RunSingle.from_config`) is
wired to SWE-agent's own APIs and should be exercised on Linux/WSL or a machine
with Docker before relying on it live.

## Attribution and licenses

* SWE-agent — MIT, Copyright (c) 2024 John Yang, Carlos E. Jimenez, Alexander
  Wettig, Shunyu Yao, Karthik Narasimhan, Ofir Press. See [`LICENSE`](../LICENSE).
  Upstream: <https://github.com/SWE-agent/SWE-agent>, base commit `3ea751c`.
* PRISM — MIT, Copyright (c) 2026 Atharva Shete. See
  [`LICENSE-PRISM`](../LICENSE-PRISM). Upstream: <https://github.com/DecoyAs/prism>,
  base commit `2876841`. Ported source files carry this attribution in their
  docstrings.
