"""Append-only orchestration timeline at ``.prism/nodes.jsonl``.

One JSON object per line. Every orchestration event (plan generated, subtask
attempt, final gate) becomes a node; costs and model calls are deltas on the
node, so the timeline is the single source of truth for spend.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .models import Node

NODES_REL = ".prism/nodes.jsonl"


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def nodes_path(workspace: Path) -> Path:
    return Path(workspace) / NODES_REL


def read_nodes(workspace: Path) -> list[Node]:
    """Read the timeline; a missing file is an empty timeline."""
    path = nodes_path(workspace)
    if not path.exists():
        return []
    nodes: list[Node] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"malformed node at {NODES_REL}:{lineno}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"malformed node at {NODES_REL}:{lineno}: expected an object")
        try:
            nodes.append(
                Node(
                    id=str(data["id"]),
                    ts=str(data["ts"]),
                    reason=str(data["reason"]),
                    status=str(data["status"]),
                    receipt=data.get("receipt"),
                    cost_delta=float(data.get("cost_delta", 0.0)),
                    calls_delta=int(data.get("calls_delta", 0)),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"malformed node at {NODES_REL}:{lineno}: {exc}") from exc
    return nodes


def append_node(
    workspace: Path,
    *,
    reason: str,
    status: str,
    receipt: str | None = None,
    cost_delta: float = 0.0,
    calls_delta: int = 0,
) -> Node:
    """Append one node and return it (with its assigned sequential id)."""
    existing = read_nodes(workspace)
    node = Node(
        id=f"n{len(existing) + 1}",
        ts=utcnow(),
        reason=reason,
        status=status,
        receipt=receipt,
        cost_delta=float(cost_delta),
        calls_delta=int(calls_delta),
    )
    path = nodes_path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(asdict(node), ensure_ascii=False, sort_keys=True) + "\n")
    return node


def head(workspace: Path) -> Node | None:
    nodes = read_nodes(workspace)
    return nodes[-1] if nodes else None


def total_cost(nodes: list[Node]) -> float:
    return round(sum(n.cost_delta for n in nodes), 6)


def total_calls(nodes: list[Node]) -> int:
    return sum(n.calls_delta for n in nodes)
