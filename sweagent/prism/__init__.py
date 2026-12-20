"""PRISM orchestration layer grafted onto SWE-agent.

Adds plan-as-file (``PLAN.md``), dependency-ordered subtasks, per-subtask
verification gates with held-out tests, escalation rounds and a timeline — on
top of SWE-agent's existing agent loop, tools, environment and model layer.

Entry point: ``sweagent prism --help`` (see ``sweagent.prism.cli``).
Ported from PRISM (MIT, (c) Atharva Shete).
"""

__all__ = [
    "cli",
    "config",
    "files",
    "loop",
    "models",
    "plan",
    "prompts",
    "sweagent_runner",
    "timeline",
    "verify",
]
