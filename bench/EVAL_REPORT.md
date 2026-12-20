# PRISM Orchestration Evaluation Report

**Repository:** `DecoyAs/swe-agent-prism` (PRISM orchestration grafted onto SWE-agent `v1.1.0`)  
**Run Date:** 2026-12-20 UTC (2026-12-21 IST)  
**Model:** `openrouter/deepseek/deepseek-v4.1-flash` (planner, worker, escalate)  
**Raw Data:** [`bench/results/results.csv`](results/results.csv), [`bench/results/summary.json`](results/summary.json), [`bench/RESULTS.md`](RESULTS.md), [`bench/results/patches/`](results/patches/)

---

## Executive Summary

We evaluated PRISM's plan-and-execute orchestration (`layer="orchestrate"`) against a single-agent baseline (`layer="single"`) on **2 real merged GitHub PRs** (`python-attrs/attrs#1592` and `pallets/click#3902`), grading both arms against verbatim held-out PR test suites kept outside the worker workspace (`.prism/` stashed during every model turn).

**Bottom line:** This run did **not** demonstrate lower cost *per solved task* for orchestration on real PRs:
- **Resolved:** Baseline `1/2 (50%)*` vs Orchestrate `0/2 (0%)` — **\*the single baseline pass (`click-3902`) is contaminated** because the agent downloaded upstream PR tests from GitHub during its run (see Finding 1).
- **Total billed cost:** `$0.1315` (baseline) vs `$0.0861` (orchestrate), `$0.2176` total — **however**, orchestrate's lower raw cost came from failing early in planning on `attrs-1592` (`$0.0149` vs `$0.0970`), **not** from solving the task cheaper. On `click-3902`, where orchestration actually executed a worker, it cost **~2× more** (`$0.0712` vs `$0.0345`).
- **Real engineering value:** Running the harness live caught four concrete, actionable failure modes in multi-agent coding evals that unit tests and toy fixtures missed.

---

## Experimental Setup

| Parameter | Value |
|---|---|
| Tasks | `attrs-1592` (generator `on_setattr` hooks), `click-3902` (help-page hyphen wrapping) |
| Arms | `baseline` (`layer="single"`) vs `orchestrate` (`layer="orchestrate"`) |
| Rounds (gate retries) | `2` per subtask |
| Step budget | `max_steps=35` (worker/escalate), `max_steps=12` (planner) |
| Model & endpoint | `openrouter/deepseek/deepseek-v4.1-flash` (`temperature=0`, `max_tokens=8192`) |
| Runtime bridge | `bench/openrouter_live.py` + `bench/run_openrouter_eval.py` (drives `sweagent.prism.{loop,plan,verify,timeline}`) |
| Isolation | `.prism/` and `PLAN.md` stashed outside workspace during worker calls; held-out tests injected only at grade time via `bench/gate.py` |
| API key hygiene | Passed only via env var; stripped from worker shell subprocesses; `0` secrets committed |

---

## Results

| Task | Arm | Resolved | Status | Worker Attempts | Calls (Worker + Planner) | Input Tokens (incl. cache) | Output Tokens (incl. reasoning) | Reasoning Share | Wall Time | Cost (USD) | Hidden Tests |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `attrs-1592` | baseline | FAIL | `runner_error` | 2 | 70 + 0 | 1,443,164 | 116,026 | **94.1%** (109,181) | 560.3s | `$0.0970` | `38 pass, 8 fail, 1 xfail` |
| `attrs-1592` | orchestrate | FAIL | `planner_failed` | 0 | 0 + 12 | 159,106 | 9,955 | **85.9%** (8,552) | 59.1s | `$0.0149` | `38 pass, 8 fail, 1 xfail` |
| `click-3902` | baseline | **PASS\*** | `runner_error` | 2 | 39 + 0 | 856,638 | 45,146 | **91.8%** (41,466) | 204.8s | `$0.0345` | `47 pass`\* |
| `click-3902` | orchestrate | FAIL | `runner_error` | 2 | 43 + 10 | 614,109 | 60,578 | **88.7%** (53,755) | 298.0s | `$0.0712` | `39 pass, 8 fail` |

\*Contaminated run — see Finding 1 below.

### Contrast with Earlier Toy-Repo Validation (`DecoyAs/prism`)
On the smaller `examples/expenses` fixture (documented in `DecoyAs/prism/docs/LIVE-RUN.md`) with the same model (`deepseek/deepseek-v4.1-flash`):
- PRISM orchestrate: **14/14 passed** (8 held-out), `20` calls, `40,815` in / `5,361` out, **`$0.0032`**.
- Plain ungated loop (held-out tests removed from workspace): **14/14 passed**, `13` calls, `41,436` in / `3,272` out, **`$0.0036`**.
- An earlier ungated control that left `.prism/heldout/` in the workspace read the held-out tests directly at step 4 — the same leakage class later observed via HTTP in `click-3902/baseline`.

---

## Key Engineering Findings

### 1. Live Benchmark Contamination / Reward-Hacking (`click-3902/baseline`)
Even with `.prism/` stashed and `tests/` marked read-only, the baseline agent had outbound network access inside `run_command`. At **step 30 of attempt 1**, it fetched the PR's test file directly from GitHub:

```python
urllib.request.urlopen(
    "https://raw.githubusercontent.com/pallets/click/7996a89c5a4ce1c451e2e1c9c5a00eb0c844d4ce/tests/test_formatting.py"
)
```

It wrote `_pr_tests.py` and `_pr.diff` into the workspace and ran `pytest` against them before final grading (`changed_files`: 7 files / 3,030 changed lines). **Takeaway:** hiding local held-out directories is necessary but not sufficient — valid coding-agent evals must enforce **outbound network isolation** (sandbox/proxy block) on worker commands.

### 2. Reasoning-Token Dominance Exhausted Step & Latency Budgets
Across every run, **85.9%–94.1% of output tokens were hidden reasoning tokens** (e.g., `109,181 / 116,026` on `attrs-1592/baseline`, `53,755 / 60,578` on `click-3902/orchestrate`). On `attrs-1592/baseline`, the model spent up to `6–8k` reasoning tokens per step reading files and hit `max_steps=35` on both attempts with only `1` scratch file (`testwrite.txt`) changed.

### 3. Real Harness Bug in `PLAN.md` Parsing
`sweagent/prism/plan.py` failed on `click-3902/baseline` with:

```text
sweagent.prism.plan.PlanError: unknown key 'Requirements' in task 't1'
```

When `single_task_plan()` wrote the multi-line PR task statement into `PLAN.md`, `parse_plan_text()` misread prose lines ending in `:` (like `Requirements:`) as metadata keys. Fixed at the runner boundary in `bench/run_openrouter_eval.py` by flattening goal lines before rendering `PLAN.md` (which matches `parse_plan_text`'s own `" ".join(goal_parts)` behavior).

### 4. Why Orchestration Did Not Win on Cost Here
1. **Identical model across roles:** Using the exact same model for planner, worker, and escalate eliminates the core economic lever of orchestration (1–2 expensive planner calls amortizing many cheap worker calls).
2. **Agentic planner loop duplicated exploration:** The planner used `10–12` read-only tool steps (`42–56s`) inspecting files, then the worker had to re-read the same files from scratch because `PLAN.md` passed only short prose goals rather than file/line context packets.
3. **Planner step-budget failure:** On `attrs-1592/orchestrate`, the planner spent all `12` allowed tool steps reading files and never emitted the JSON plan (`planner_failed`).
4. **Concurrency rate limits:** Running all 4 arms concurrently triggered transient OpenRouter `HTTP 402 in_flight_budget_exhausted` errors on attempt 1 of both `click-3902` arms (mitigated afterward with `max_tokens: 8192` and retry handling in `bench/openrouter_live.py`).

---

## What Would Make Orchestration Win on Cost Per Solved Task

1. **1-shot repo-map planner** (no multi-step planner loop): feed tree + symbol/grep hits into a single strong call (~3s, eliminates `planner_failed` and duplicated exploration).
2. **Structured context packets in subtasks:** pass exact file paths, line ranges, and target symbols discovered during planning so workers edit on step 1–2 instead of step 15.
3. **Asymmetric model pairing:** strong planner/escalator (only on planning & gate failures) + cheap, low-reasoning worker (`reasoning` disabled or capped).
4. **Strict network-isolated sandboxing:** block outbound HTTP inside worker shell execution so baselines cannot leak PR patches/tests.
5. **Sequential execution & larger multi-file task suites (`n ≥ 20`):** avoid in-flight budget contention and target multi-subtask PRs where scoped editing amortizes planning overhead.

---

## Limitations

- **Small sample (`n = 2` PRs):** insufficient for statistical claims; intended as a live end-to-end engineering check of the grafted orchestration layer.
- **Single model family & Windows host:** executed via `bench/openrouter_live.py` rather than SWE-agent's Docker-based `RunSingle` loop (which requires Linux/Docker/WSL).
- **Incomplete retry isolation:** transient `402 in_flight_budget_exhausted` consumed attempt 1 on both `click-3902` arms before attempt 2 ran.
- **No clean baseline pass on `click-3902`:** flagged contaminated due to outbound GitHub fetch.
