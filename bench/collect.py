"""Collect live benchmark runs into the committed result sheet.

Reads ``<runs-dir>/<task>/<arm>/result.json`` (written by ``run_eval.py``) and
writes:

* ``bench/results/summary.json``  - trimmed machine-readable records
* ``bench/results/results.csv``   - flat one-row-per-run table
* ``bench/results/patches/``      - final diffs for each run
* ``bench/RESULTS.md``            - human-readable result sheet

No API keys or raw model logs are copied into the repository.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
TASKS_FILE = BENCH_DIR / "tasks.json"
RESULTS_DIR = BENCH_DIR / "results"
EPHEMERAL = (".hypothesis/", ".coverage", "htmlcov/")
ARMS = ("baseline", "orchestrate")
ARM_LABEL = {"baseline": "Single agent (baseline)", "orchestrate": "PRISM orchestrate"}


def _slim_gate(g: dict | None) -> dict:
    if not g:
        return {}
    return {
        "exit": g.get("exit"),
        "passed": g.get("passed"),
        "summary": g.get("summary"),
        "counts": g.get("counts", {}),
        "elapsed_s": g.get("elapsed_s"),
    }


def _keep_file(rel: str) -> bool:
    return not rel.startswith(EPHEMERAL) and rel != "PLAN.md"


def _trim_record(raw: dict, patch_dir: Path, task_id: str, arm: str) -> dict:
    grade = raw.get("grade", {})
    fv = raw.get("final_verification")
    if fv:
        fv = {
            k: fv.get(k)
            for k in ("tier", "passed", "oracle", "summary", "receipt", "test_edits_reverted")
        }
    plan = raw.get("plan")
    if plan:
        plan = {
            "title": plan.get("title"),
            "tasks": [
                {
                    "id": t.get("id"),
                    "title": t.get("title"),
                    "goal": (t.get("goal") or "")[:800],
                    "owns": t.get("owns", []),
                    "do_not_touch": t.get("do_not_touch", []),
                    "depends_on": t.get("depends_on", []),
                }
                for t in plan.get("tasks", [])
            ],
        }
    metrics = raw.get("metrics", {})
    planner = []
    for e in metrics.get("planner", []):
        entry = {k: v for k, v in e.items() if k != "final_text"}
        entry["final_text"] = (e.get("final_text") or "")[:1000]
        planner.append(entry)
    workers = []
    for e in metrics.get("worker", []):
        entry = {k: v for k, v in e.items() if k != "final_text_tail"}
        entry["final_text_tail"] = (e.get("final_text_tail") or "")[:600]
        workers.append(entry)
    nodes = [
        {
            "reason": n.get("reason"),
            "status": n.get("status"),
            "receipt": n.get("receipt"),
            "calls_delta": n.get("calls_delta"),
            "cost_delta": n.get("cost_delta"),
        }
        for n in raw.get("timeline", {}).get("nodes", [])
    ]
    changed = [f for f in raw.get("changed_files", []) if _keep_file(f)]
    rec = {
        "task": task_id,
        "arm": arm,
        "title": raw.get("title"),
        "repo": raw.get("repo"),
        "pr": raw.get("pr"),
        "base_commit": raw.get("base_commit"),
        "merge_commit": raw.get("merge_commit"),
        "worker_model": raw.get("worker_model"),
        "escalate_model": raw.get("escalate_model"),
        "planner_model": raw.get("planner_model"),
        "rounds": raw.get("rounds"),
        "started_at": raw.get("started_at"),
        "wall_elapsed_s": raw.get("wall_elapsed_s"),
        "status": raw.get("status"),
        "ok": raw.get("ok"),
        "resolved": bool(raw.get("resolved", False)),
        "grade": {
            "resolved": bool(grade.get("resolved", False)),
            "repo_pass": bool(grade.get("repo_pass", False)),
            "hidden_pass": bool(grade.get("hidden_pass", False)),
            "repo": _slim_gate(grade.get("repo")),
            "hidden": _slim_gate(grade.get("hidden")),
            "combined": _slim_gate(grade.get("combined")),
        },
        "final_verification": fv,
        "plan": plan,
        "plan_error": raw.get("plan_error"),
        "timeline": {
            "cost_usd": raw.get("timeline", {}).get("cost_usd"),
            "calls": raw.get("timeline", {}).get("calls"),
            "nodes": nodes,
        },
        "metrics": {
            "planner": planner,
            "worker": workers,
            "totals": metrics.get("totals", {}),
        },
        "changed_files": changed,
        "changed_lines": raw.get("changed_lines"),
        "errors": raw.get("errors", []),
    }
    src_patch = patch_dir.parent / "final.patch"
    if src_patch.exists():
        text = _filter_patch(src_patch.read_text(encoding="utf-8", errors="replace"))
        if text.strip():
            dst = RESULTS_DIR / "patches" / f"{task_id}-{arm}.patch"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(text, encoding="utf-8", newline="\n")
            rec["patch"] = str(dst.relative_to(BENCH_DIR)).replace("\\", "/")
    return rec


def _filter_patch(text: str) -> str:
    blocks: list[str] = []
    cur: list[str] = []
    rel: str | None = None

    def flush() -> None:
        if cur and rel and _keep_file(rel):
            blocks.append("".join(cur))

    for line in text.splitlines(keepends=True):
        if line.startswith("--- a/"):
            flush()
            rel = line[len("--- a/") :].strip()
            cur = [line]
        else:
            cur.append(line)
    flush()
    return "".join(blocks)


def _counts_text(g: dict) -> str:
    c = g.get("counts", {}) if g else {}
    if not c:
        return g.get("summary", "-") if g else "-"
    parts = []
    for key, short in (("passed", "pass"), ("failed", "fail"), ("errors", "err"), ("skipped", "skip"), ("xfailed", "xfail"), ("deselected", "deselect")):
        if c.get(key):
            parts.append(f"{c[key]} {short}")
    return ", ".join(parts) or "-"


def _fmt_sec(v) -> str:
    try:
        return f"{float(v):.1f}s"
    except (TypeError, ValueError):
        return "-"


def _num(v, default=0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float(default)


def _tok(totals: dict, key: str) -> int:
    t = totals.get("all_tokens", {})
    return int(t.get(key, 0) or 0)


def _build_summary(records: dict[tuple[str, str], dict], tasks: list[dict]) -> dict:
    per_task = []
    for task in tasks:
        row = {"task": task["id"], "title": task["title"], "arms": {}}
        for arm in ARMS:
            rec = records.get((task["id"], arm))
            if rec is None:
                row["arms"][arm] = None
                continue
            t = rec["metrics"].get("totals", {})
            row["arms"][arm] = {
                "resolved": rec["resolved"],
                "status": rec["status"],
                "hidden_pass": rec["grade"]["hidden_pass"],
                "repo_pass": rec["grade"]["repo_pass"],
                "worker_attempts": t.get("worker_attempts", 0),
                "worker_escalations": t.get("worker_escalated_attempts", 0),
                "worker_calls": t.get("worker_calls", 0),
                "planner_calls": t.get("planner_calls", 0),
                "all_calls": t.get("all_calls", 0),
                "worker_elapsed_s": t.get("worker_elapsed_s", 0),
                "planner_elapsed_s": t.get("planner_elapsed_s", 0),
                "wall_elapsed_s": rec["wall_elapsed_s"],
                "all_tokens": t.get("all_tokens", {}),
                "changed_files": len(rec["changed_files"]),
                "changed_lines": rec["changed_lines"],
                "hidden": _counts_text(rec["grade"]["hidden"]),
                "combined": _counts_text(rec["grade"]["combined"]),
                "plan_tasks": len(rec["plan"]["tasks"]) if rec["plan"] else 0,
            }
        if records.get((task["id"], "orchestrate")):
            row["plan"] = records[(task["id"], "orchestrate")].get("plan")
        per_task.append(row)

    agg_arms = {}
    for arm in ARMS:
        arm_recs = [records[(t["id"], arm)] for t in tasks if (t["id"], arm) in records]
        n = len(arm_recs)
        if not n:
            agg_arms[arm] = {"n": 0}
            continue

        def mean(fn) -> float:
            return round(sum(fn(r) for r in arm_recs) / n, 2)

        agg_arms[arm] = {
            "n": n,
            "resolved": sum(1 for r in arm_recs if r["resolved"]),
            "resolved_rate": round(sum(1 for r in arm_recs if r["resolved"]) / n, 4),
            "hidden_pass": sum(1 for r in arm_recs if r["grade"]["hidden_pass"]),
            "repo_pass": sum(1 for r in arm_recs if r["grade"]["repo_pass"]),
            "mean_worker_attempts": mean(lambda r: r["metrics"].get("totals", {}).get("worker_attempts", 0)),
            "mean_worker_calls": mean(lambda r: r["metrics"].get("totals", {}).get("worker_calls", 0)),
            "mean_planner_calls": mean(lambda r: r["metrics"].get("totals", {}).get("planner_calls", 0)),
            "mean_all_calls": mean(lambda r: r["metrics"].get("totals", {}).get("all_calls", 0)),
            "mean_worker_elapsed_s": mean(lambda r: r["metrics"].get("totals", {}).get("worker_elapsed_s", 0)),
            "mean_planner_elapsed_s": mean(lambda r: r["metrics"].get("totals", {}).get("planner_elapsed_s", 0)),
            "mean_wall_elapsed_s": mean(lambda r: r.get("wall_elapsed_s", 0)),
            "total_tokens": {
                k: sum(int(r["metrics"].get("totals", {}).get("all_tokens", {}).get(k, 0) or 0) for r in arm_recs)
                for k in ("input", "output", "reasoning", "cache_read", "cache_write", "in_total", "out_total")
            },
            "total_cost_usd": round(sum(_num(r["metrics"].get("totals", {}).get("cost_usd", 0)) for r in arm_recs), 6),
        }
    base = agg_arms.get("baseline", {})
    orch = agg_arms.get("orchestrate", {})
    if base.get("n") and orch.get("n"):
        delta_pp = round((orch["resolved_rate"] - base["resolved_rate"]) * 100, 1)
        paired = []
        for task in tasks:
            b = records.get((task["id"], "baseline"))
            o = records.get((task["id"], "orchestrate"))
            if b and o:
                paired.append(
                    {
                        "task": task["id"],
                        "baseline": b["resolved"],
                        "orchestrate": o["resolved"],
                        "delta": int(o["resolved"]) - int(b["resolved"]),
                    }
                )
    else:
        delta_pp = None
        paired = []
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "rounds": 2,
            "worker_model_default": "opencode/deepseek-v4.1-flash-free",
            "escalate_model": "opencode/big-pickle",
            "planner_model": "opencode/deepseek-v4.1-flash-free",
            "pricing": "all models free ($0.00 billed); token counts still reported",
            "resolved_definition": "final tree passes repo tests AND the PR's held-out tests injected at grade time",
        },
        "aggregate": {"arms": agg_arms, "resolved_rate_delta_pp": delta_pp, "paired": paired},
        "tasks": per_task,
    }


def _write_csv(records: dict[tuple[str, str], dict], tasks: list[dict]) -> None:
    cols = [
        "task", "arm", "resolved", "hidden_pass", "repo_pass", "status",
        "worker_model", "escalate_model", "planner_model", "rounds",
        "worker_attempts", "worker_escalations", "worker_calls", "planner_calls", "all_calls",
        "worker_elapsed_s", "planner_elapsed_s", "wall_elapsed_s",
        "input_tokens", "output_tokens", "reasoning_tokens", "cache_read_tokens",
        "cache_write_tokens", "in_total_tokens", "out_total_tokens",
        "changed_files", "changed_lines",
        "hidden_passed", "hidden_failed", "hidden_errors",
        "combined_passed", "combined_failed", "combined_errors",
        "receipt",
    ]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "results.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for task in tasks:
            for arm in ARMS:
                r = records.get((task["id"], arm))
                if r is None:
                    continue
                t = r["metrics"].get("totals", {})
                hidden = r["grade"]["hidden"].get("counts", {})
                combined = r["grade"]["combined"].get("counts", {})
                fv = r.get("final_verification") or {}
                w.writerow(
                    {
                        "task": r["task"],
                        "arm": arm,
                        "resolved": r["resolved"],
                        "hidden_pass": r["grade"]["hidden_pass"],
                        "repo_pass": r["grade"]["repo_pass"],
                        "status": r["status"],
                        "worker_model": r["worker_model"],
                        "escalate_model": r["escalate_model"],
                        "planner_model": r["planner_model"] or "",
                        "rounds": r["rounds"],
                        "worker_attempts": t.get("worker_attempts", 0),
                        "worker_escalations": t.get("worker_escalated_attempts", 0),
                        "worker_calls": t.get("worker_calls", 0),
                        "planner_calls": t.get("planner_calls", 0),
                        "all_calls": t.get("all_calls", 0),
                        "worker_elapsed_s": t.get("worker_elapsed_s", 0),
                        "planner_elapsed_s": t.get("planner_elapsed_s", 0),
                        "wall_elapsed_s": r["wall_elapsed_s"],
                        "input_tokens": _tok(r["metrics"].get("totals", {}), "input"),
                        "output_tokens": _tok(r["metrics"].get("totals", {}), "output"),
                        "reasoning_tokens": _tok(r["metrics"].get("totals", {}), "reasoning"),
                        "cache_read_tokens": _tok(r["metrics"].get("totals", {}), "cache_read"),
                        "cache_write_tokens": _tok(r["metrics"].get("totals", {}), "cache_write"),
                        "in_total_tokens": _tok(r["metrics"].get("totals", {}), "in_total"),
                        "out_total_tokens": _tok(r["metrics"].get("totals", {}), "out_total"),
                        "changed_files": len(r["changed_files"]),
                        "changed_lines": r["changed_lines"],
                        "hidden_passed": hidden.get("passed", 0),
                        "hidden_failed": hidden.get("failed", 0),
                        "hidden_errors": hidden.get("errors", 0),
                        "combined_passed": combined.get("passed", 0),
                        "combined_failed": combined.get("failed", 0),
                        "combined_errors": combined.get("errors", 0),
                        "receipt": fv.get("receipt") or "",
                    }
                )


def _write_markdown(summary: dict, records: dict[tuple[str, str], dict], tasks: list[dict]) -> None:
    agg = summary["aggregate"]
    arms = agg["arms"]
    base = arms.get("baseline", {})
    orch = arms.get("orchestrate", {})
    n_tasks = len(tasks)
    lines: list[str] = []
    A = lines.append

    A("# Live benchmark: does PRISM orchestration improve task results?")
    A("")
    A("_Generated by `bench/collect.py` from live runs on "
      + summary["generated_at"][:10]
      + ". Every number below comes from a recorded `result.json`; no result is hand-entered._")
    A("")
    A("## Headline")
    A("")
    if base.get("n") and orch.get("n"):
        A(
            f"Across **{n_tasks} real PR tasks** (2 arms each, {base.get('n')} baseline + {orch.get('n')} orchestrated runs), "
            f"**PRISM orchestration solved {orch['resolved']}/{orch['n']} ({orch['resolved_rate']*100:.0f}%)** "
            f"vs **{base['resolved']}/{base['n']} ({base['resolved_rate']*100:.0f}%)** for the plain single agent: "
            f"**delta {agg['resolved_rate_delta_pp']:+.0f} percentage points**."
        )
    else:
        A("_Incomplete runs: baseline or orchestrate records are missing._")
    A("")
    A("> Scope note: this is a small live benchmark (n=2 tasks) meant to test the grafted PRISM orchestration loop "
      "with a real free model. It is not a SWE-bench leaderboard claim.")
    A("")
    A("| Task | Baseline | PRISM orchestrate | Delta | Hidden tests (baseline -> orchestrate) |")
    A("|---|---|---|---|---|")
    for task in summary["tasks"]:
        b = task["arms"].get("baseline")
        o = task["arms"].get("orchestrate")
        if not b or not o:
            A(f"| `{task['task']}` | {'pending' if not b else ('PASS' if b['resolved'] else 'FAIL')} | "
              f"{'pending' if not o else ('PASS' if o['resolved'] else 'FAIL')} | - | - |")
            continue
        bmark = "PASS" if b["resolved"] else "FAIL"
        omark = "PASS" if o["resolved"] else "FAIL"
        delta = ("+" if o["resolved"] and not b["resolved"] else "") + str(int(o["resolved"]) - int(b["resolved"]))
        A(f"| `{task['task']}` | {bmark} | {omark} | {delta} | `{b['hidden']}` -> `{o['hidden']}` |")
    A("")
    A("## Aggregate metrics")
    A("")
    A("| Metric | Baseline (single agent) | PRISM orchestrate | Delta |")
    A("|---|---:|---:|---:|")
    if base.get("n") and orch.get("n"):
        def row_s(label: str, bs: str, os_: str, ds: str) -> None:
            A(f"| {label} | {bs} | {os_} | {ds} |")

        row_s(
            "Resolved (all repo + held-out tests)",
            f"{base['resolved']}/{base['n']} ({base['resolved_rate']*100:.0f}%)",
            f"{orch['resolved']}/{orch['n']} ({orch['resolved_rate']*100:.0f}%)",
            f"{agg['resolved_rate_delta_pp']:+.0f} pp",
        )
        for label, key in (
            ("Mean worker attempts per task", "mean_worker_attempts"),
            ("Mean worker model calls per task", "mean_worker_calls"),
            ("Mean planner model calls per task", "mean_planner_calls"),
            ("Mean total model calls per task", "mean_all_calls"),
        ):
            bv, ov = base[key], orch[key]
            row_s(label, f"{bv:.2f}", f"{ov:.2f}", f"{ov - bv:+.2f}")
        for label, key in (
            ("Mean worker model time per task", "mean_worker_elapsed_s"),
            ("Mean planner model time per task", "mean_planner_elapsed_s"),
            ("Mean wall time per task (incl. gates)", "mean_wall_elapsed_s"),
        ):
            bv, ov = base[key], orch[key]
            row_s(label, f"{bv:.1f}s", f"{ov:.1f}s", f"{ov - bv:+.1f}s")
        bt, ot = base["total_tokens"], orch["total_tokens"]
        A(f"| Input tokens (all runs, incl. cache read) | {bt['in_total']:,} | {ot['in_total']:,} | {ot['in_total']-bt['in_total']:+,} |")
        A(f"| Output tokens (all runs, incl. reasoning) | {bt['out_total']:,} | {ot['out_total']:,} | {ot['out_total']-bt['out_total']:+,} |")
        A(f"| Billed cost (USD, all free models) | ${base['total_cost_usd']:.2f} | ${orch['total_cost_usd']:.2f} | $0.00 |")
    A("")
    A("## Protocol (what was actually run)")
    A("")
    A("- **Tasks:** real merged PRs from public Python repos. The workspace is the PR's base commit. "
      "The task statement is derived from the PR/issue (no gold patch, no hidden tests shown to the worker). "
      "Held-out tests are the PR's merged test file(s) for the changed behavior, kept outside the workspace and "
      "injected only at grading time. The same gate is used for both arms.")
    A("- **Baseline arm:** a single worker run with the full task statement. Up to 2 rounds; on a failed gate the "
      "second attempt uses the escalate model and receives the gate's failure output as feedback. "
      "This is the PRISM `layer=\"single\"` path.")
    A("- **Orchestrate arm:** planner call -> validated `PLAN.md` with subtasks, owned globs and dependencies -> "
      "one worker run per subtask in dependency order -> verification gate after each subtask -> plan-final gate. "
      "Up to 2 rounds per subtask (first attempt worker model, retry uses escalate model + gate feedback). "
      "In this benchmark the held-out tests are the whole PR test file, so they gate the final subtask and the "
      "plan-final gate; earlier subtask gates run the repo test suite only.")
    A(f"- **Models (OpenCode CLI, free):** worker `deepseek-v4.1-flash-free`, planner `deepseek-v4.1-flash-free`, "
      "escalation `big-pickle`. Billed cost was $0.00 for every call.")
    A("- **Worker/planner runtime:** the grafted PRISM modules (`sweagent/prism/loop.py`, `plan.py`, `verify.py`, "
      "`timeline.py`, `prompts.py`) drive the run. SWE-agent's own `RunSingle` loop needs Docker/WSL/Linux and is not "
      "available on this Windows host, so the live model calls go through the OpenCode CLI agent "
      "(`opencode run --standalone --auto --format json`) as the `SubtaskRunner`. "
      "The real SWE-agent adapter is covered by offline tests, not by this live run.")
    A("- **Metrics:** model calls are OpenCode `step_finish` events (one per model turn), tokens come from the same "
      "events, wall time is measured around the whole arm including verification gates. "
      "`resolved` is an independent re-grade of the final tree with the repo tests plus held-out tests injected.")
    A("- **Secrets:** the API key was read from a file outside the repo and passed only via environment variables. "
      "No key or raw worker log is committed.")
    A("")
    A("### Held-out / gold validation")
    A("")
    A("Each task fixture was validated before the live runs: the PR's merge commit with the repo tests plus the "
      "held-out file passes; the base commit's repo tests pass but the held-out file fails. Full command log is in "
      "`bench/VALIDATION.md`.")
    A("")
    A("## Per-task results")
    A("")
    for task in tasks:
        tid = task["id"]
        b = records.get((tid, "baseline"))
        o = records.get((tid, "orchestrate"))
        A(f"### `{tid}` - {task['title']}")
        A("")
        A(f"- PR: {task['pr']} | base `{task['base_commit'][:12]}` -> merge `{task['merge_commit'][:12]}`")
        A(f"- Held-out file(s): {', '.join('`' + h + '`' for h in task.get('heldout', []))} "
          f"(from {', '.join('`' + s + '`' for s in task.get('heldout_source', []))})")
        A("")
        A("| | Baseline | PRISM orchestrate |")
        A("|---|---|---|")
        if b and o:
            A(f"| Resolved (independent re-grade) | {'PASS' if b['resolved'] else 'FAIL'} | {'PASS' if o['resolved'] else 'FAIL'} |")
            A(f"| Loop status | `{b['status']}` | `{o['status']}` |")
            A(f"| Repo tests (final tree) | `{_counts_text(b['grade']['repo'])}` | `{_counts_text(o['grade']['repo'])}` |")
            A(f"| Held-out tests only | `{_counts_text(b['grade']['hidden'])}` | `{_counts_text(o['grade']['hidden'])}` |")
            A(f"| Repo + held-out combined | `{_counts_text(b['grade']['combined'])}` | `{_counts_text(o['grade']['combined'])}` |")
            A(f"| Worker attempts (escalations) | {b['metrics']['totals'].get('worker_attempts', 0)} ({b['metrics']['totals'].get('worker_escalated_attempts', 0)}) | "
              f"{o['metrics']['totals'].get('worker_attempts', 0)} ({o['metrics']['totals'].get('worker_escalated_attempts', 0)}) |")
            A(f"| Model calls (worker + planner) | {b['metrics']['totals'].get('worker_calls', 0)} + 0 | "
              f"{o['metrics']['totals'].get('worker_calls', 0)} + {o['metrics']['totals'].get('planner_calls', 0)} |")
            A(f"| Model time (worker / planner) | {_fmt_sec(b['metrics']['totals'].get('worker_elapsed_s'))} / - | "
              f"{_fmt_sec(o['metrics']['totals'].get('worker_elapsed_s'))} / {_fmt_sec(o['metrics']['totals'].get('planner_elapsed_s'))} |")
            A(f"| Wall time incl. gates | {_fmt_sec(b['wall_elapsed_s'])} | {_fmt_sec(o['wall_elapsed_s'])} |")
            bt = b["metrics"]["totals"].get("all_tokens", {})
            ot = o["metrics"]["totals"].get("all_tokens", {})
            A(f"| Input tokens (in+ = input + cache) | {bt.get('in_total', 0):,} | {ot.get('in_total', 0):,} |")
            A(f"| Output tokens (out+ = output + reasoning) | {bt.get('out_total', 0):,} | {ot.get('out_total', 0):,} |")
            A(f"| Changed files / changed lines | {len(b['changed_files'])} / {b['changed_lines']} | {len(o['changed_files'])} / {o['changed_lines']} |")
            A("")
            A("**Baseline attempts**")
            A("")
            for w in b["metrics"].get("worker", []):
                A(f"- attempt {int(w.get('attempt', 0)) + 1} (`{w.get('model')}`, {w.get('role')}): "
                  f"{w.get('steps', 0)} calls, {_fmt_sec(w.get('elapsed_s'))}, tool uses {w.get('tool_uses', 0)}, "
                  f"prompt chars {w.get('prompt_chars', 0)}, feedback={bool(w.get('feedback'))}, exit={w.get('exit')}"
                  + (f", **error:** `{str(w.get('error'))[:180]}`" if w.get("error") else ""))
            A("")
            A("**Orchestrate plan**")
            A("")
            if o.get("plan"):
                A(f"Plan title: `{o['plan'].get('title')}`")
                A("")
                A("| Subtask | Owns | Depends on |")
                A("|---|---|---|")
                for pt in o["plan"].get("tasks", []):
                    A(f"| `{pt['id']}` {pt['title']} | {', '.join('`' + x + '`' for x in pt.get('owns', []))} | "
                      f"{', '.join(pt.get('depends_on', [])) or '-'} |")
                A("")
            else:
                A(f"Planner produced no valid plan: `{o.get('plan_error')}`")
                A("")
            A("**Orchestrate worker attempts**")
            A("")
            for w in o["metrics"].get("worker", []):
                A(f"- `{w.get('subtask')}` attempt {int(w.get('attempt', 0)) + 1} ({w.get('title')}; `{w.get('model')}`, {w.get('role')}): "
                  f"{w.get('steps', 0)} calls, {_fmt_sec(w.get('elapsed_s'))}, tool uses {w.get('tool_uses', 0)}, "
                  f"prompt chars {w.get('prompt_chars', 0)}, feedback={bool(w.get('feedback'))}, exit={w.get('exit')}"
                  + (f", **error:** `{str(w.get('error'))[:180]}`" if w.get("error") else ""))
            A("")
            A("**Gate timeline (orchestrate)**")
            A("")
            for n in o["timeline"].get("nodes", []):
                A(f"- `{n.get('status')}` - {n.get('reason')}" + (f" - {n.get('receipt')}" if n.get("receipt") else ""))
            A("")
            A("**Gate timeline (baseline)**")
            A("")
            for n in b["timeline"].get("nodes", []):
                A(f"- `{n.get('status')}` - {n.get('reason')}" + (f" - {n.get('receipt')}" if n.get("receipt") else ""))
            A("")
    A("## Honest limitations")
    A("")
    A("- **Tiny sample (n=2).** Each task is a real PR, but 2 tasks cannot establish a general improvement; "
      "they test whether the orchestration loop works live and what it costs on these tasks.")
    A("- **Free models only.** The worker/planner are `deepseek-v4.1-flash-free` on OpenCode Zen via the OpenCode CLI; "
      "results may differ with stronger models or other providers.")
    A("- **Grafted loop, CLI worker.** This exercises the PRISM orchestration modules grafted into SWE-agent, "
      "not SWE-agent's own Docker-based `RunSingle` agent loop (unavailable on this Windows host without Docker/WSL). "
      "The graft's real SWE-agent runner remains offline-tested only.")
    A("- **Held-out scoping.** For orchestrate runs the held-out file is a full PR test file, not split per subtask; "
      "it gates the final subtask and the plan-final gate, while earlier subtask gates run the repo suite. "
      "Baseline gates include the held-out tests from the first attempt. Retry feedback can therefore include hidden "
      "test output for both arms.")
    A("- **Token/cost accounting.** Token counts are summed from the CLI's `step_finish` events (including cached input "
      "reads and reasoning tokens). Billed cost was $0; wall time includes pytest gates (which differ in count between "
      "arms) and local setup.")
    A("- **One known pre-existing test failure** in click (`tests/test_utils/test__expand_args.py::test_expand_args`) "
      "was deselected for both arms and the gold check; it is unrelated to the PR.")
    A("- **Task statements are authored** from the PR/issue behavior and requirements, not copied verbatim from a "
      "hidden SWE-bench-style dataset; held-out tests are verbatim from each PR's merged tests.")
    A("")
    A("## Files")
    A("")
    A("- `bench/live.py` - OpenCode CLI worker/planner bridge, event parser, workspace stashing of plans/held-out tests")
    A("- `bench/run_eval.py` - per-task/arm live runner + independent re-grade")
    A("- `bench/gate.py`, `bench/empty_pytest.ini` - external pytest gate used by `verify()` and final grading")
    A("- `bench/setup.py` - recreates base worktrees, venvs and held-out fixtures")
    A("- `bench/collect.py` - regenerates `bench/results/summary.json`, `bench/results/results.csv`, patches and this file")
    A("- `bench/results/summary.json` / `bench/results/results.csv` - numbers behind the tables")
    A("- `bench/results/patches/` - final diffs produced by each arm")
    A("- `bench/heldout/<task>/` - verbatim held-out test files from the merged PRs")
    A("")
    A("## Reproduce")
    A("")
    A("```powershell")
    A("python bench/setup.py --work-root C:/Temp/prism-bench")
    A("# per task and arm (the two tasks can run in parallel; each worker call is live)")
    A("python bench/run_eval.py --task attrs-1592 --arm baseline --base-dir C:/Temp/prism-bench/src-attrs-1592 `")
    A("  --venv-dir C:/Temp/prism-bench/venv-attrs-1592 --heldout-dir C:/Temp/prism-bench/heldout/attrs-1592 `")
    A("  --runs-dir C:/Temp/prism-bench/runs --key-file C:/path/to/key.txt")
    A("# ... repeat for attrs-1592 orchestrate, click-3902 baseline, click-3902 orchestrate ...")
    A("python bench/collect.py --runs-dir C:/Temp/prism-bench/runs")
    A("```")
    A("")
    A("`run_eval.py` reads the OpenCode API key from `--key-file` or the `OPENCODE_API_KEY` environment variable; "
      "it never writes the key to disk.")
    A("")
    (BENCH_DIR / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--tasks-file", default=str(TASKS_FILE))
    args = ap.parse_args(argv)

    runs = Path(args.runs_dir)
    tasks = json.loads(Path(args.tasks_file).read_text(encoding="utf-8"))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    records: dict[tuple[str, str], dict] = {}
    missing: list[str] = []
    for task in tasks:
        for arm in ARMS:
            path = runs / task["id"] / arm / "result.json"
            if not path.exists():
                missing.append(f"{task['id']}/{arm}")
                continue
            raw = json.loads(path.read_text(encoding="utf-8"))
            records[(task["id"], arm)] = _trim_record(raw, path, task["id"], arm)

    summary = _build_summary(records, tasks)
    summary["missing"] = missing
    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    _write_csv(records, tasks)
    _write_markdown(summary, records, tasks)
    print(f"collected {len(records)} runs; missing: {missing or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
