"""Tests for the appended node timeline."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from sweagent.prism.models import Node
from sweagent.prism.timeline import (
    NODES_REL,
    append_node,
    head,
    nodes_path,
    read_nodes,
    total_calls,
    total_cost,
    utcnow,
)


def test_missing_timeline_is_empty(tmp_path: Path):
    assert read_nodes(tmp_path) == []
    assert head(tmp_path) is None
    assert nodes_path(tmp_path) == tmp_path / NODES_REL


def test_append_assigns_sequential_ids_and_persists_jsonl(tmp_path: Path):
    first = append_node(tmp_path, reason="plan loaded", status="planned")
    second = append_node(
        tmp_path,
        reason="t1 Fix add",
        status="done",
        receipt="verified: tier 2",
        cost_delta=0.05,
        calls_delta=3,
    )

    assert first.id == "n1"
    assert second.id == "n2"
    assert second.receipt == "verified: tier 2"
    assert second.cost_delta == 0.05
    assert second.calls_delta == 3
    lines = (tmp_path / NODES_REL).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    data = json.loads(lines[1])
    assert data["id"] == "n2"
    assert data["reason"] == "t1 Fix add"
    assert data["status"] == "done"
    assert data["cost_delta"] == 0.05
    assert data["calls_delta"] == 3
    assert set(data) == {"id", "ts", "reason", "status", "receipt", "cost_delta", "calls_delta"}


def test_read_nodes_round_trip_and_head(tmp_path: Path):
    a = append_node(tmp_path, reason="one", status="planned")
    b = append_node(tmp_path, reason="two \u00b7 unicode", status="failed", receipt="FAIL \u00b7 tier 2", cost_delta=0.25, calls_delta=4)

    nodes = read_nodes(tmp_path)
    assert nodes == [a, b]
    assert head(tmp_path) == b
    assert [(n.id, n.status) for n in nodes] == [("n1", "planned"), ("n2", "failed")]
    assert total_cost(nodes) == 0.25
    assert total_calls(nodes) == 4


def test_total_cost_rounds_and_skips_blank_lines(tmp_path: Path):
    append_node(tmp_path, reason="a", status="planned", cost_delta=0.1, calls_delta=1)
    append_node(tmp_path, reason="b", status="done", cost_delta=0.2, calls_delta=2)
    with (tmp_path / NODES_REL).open("a", encoding="utf-8") as f:
        f.write("\n   \n")
    nodes = read_nodes(tmp_path)
    assert len(nodes) == 2
    assert total_cost(nodes) == 0.3
    assert total_calls(nodes) == 3


@pytest.mark.parametrize(
    "line",
    [
        "not json at all",
        "[]",
        '{"id": "n1"}',
        '{"id": 1, "ts": "t", "reason": "r", "status": "s", "cost_delta": "not-a-number"}',
    ],
)
def test_malformed_lines_raise_value_error(tmp_path: Path, line: str):
    path = tmp_path / NODES_REL
    path.parent.mkdir(parents=True)
    path.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_nodes(tmp_path)


def test_utcnow_is_iso_z():
    stamp = utcnow()
    assert stamp.endswith("Z")
    assert len(stamp) == 20
    assert stamp[4] == "-" and stamp[10] == "T"


def test_head_returns_plain_node_dataclass(tmp_path: Path):
    append_node(tmp_path, reason="only", status="planned")
    h = head(tmp_path)
    assert isinstance(h, Node)
    assert h.reason == "only"
