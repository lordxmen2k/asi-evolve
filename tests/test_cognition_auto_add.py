"""Tests for the --cognition-auto-add feature.

Covers the helper that extracts an Analyzer summary from the latest
pipeline node (used by Runner.run()'s auto-add hook) plus the
RunOptions field wiring and CLI flag.

These are pure-Python unit tests — no LLM calls, no FAISS rebuilds.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest


def test_latest_node_summary_returns_analysis_when_present():
    """If latest node has analysis text, use it as content."""
    from asi_evolve.runner import _latest_node_summary
    node = MagicMock()
    node.id = 7
    node.name = "alpha_fix"
    node.analysis = "Switched to built-in max() for clarity."
    node.motivation = "fallback unused"
    node.results = {"score": 1.0}
    db = MagicMock()
    db.get_all.return_value = [node]
    pipeline = MagicMock(database=db)
    out = _latest_node_summary(pipeline)
    assert out is not None
    assert out["content"] == "Switched to built-in max() for clarity."
    assert out["name"] == "alpha_fix"
    assert out["score"] == 1.0


def test_latest_node_summary_falls_back_to_motivation():
    """When analysis is empty, motivation is used."""
    from asi_evolve.runner import _latest_node_summary
    node = MagicMock()
    node.id = 2
    node.name = "no_analysis_node"
    node.analysis = ""
    node.motivation = "Docstring clarity matters."
    node.results = {"score": 0.5}
    db = MagicMock()
    db.get_all.return_value = [node]
    pipeline = MagicMock(database=db)
    out = _latest_node_summary(pipeline)
    assert out["content"] == "Docstring clarity matters."


def test_latest_node_summary_returns_none_when_pipeline_empty():
    """If no nodes exist yet, helper returns None."""
    from asi_evolve.runner import _latest_node_summary
    db = MagicMock()
    db.get_all.return_value = []
    pipeline = MagicMock(database=db)
    assert _latest_node_summary(pipeline) is None


def test_latest_node_summary_returns_none_on_crash():
    """A crashed eval (temp.error present) should NOT pollute cognition
    with a traceback. Returns None to signal caller to skip auto-add."""
    from asi_evolve.runner import _latest_node_summary
    node = MagicMock()
    node.id = 9
    node.name = "broken_node"
    node.analysis = "Traceback (most recent call last):\n  NameError: x"
    node.motivation = ""
    node.results = {"score": 0.0, "temp": {"error": "NameError: x is not defined"}}
    db = MagicMock()
    db.get_all.return_value = [node]
    pipeline = MagicMock(database=db)
    assert _latest_node_summary(pipeline) is None


def test_latest_node_summary_returns_none_when_no_pipeline():
    """Helper is defensive: missing pipeline.database returns None."""
    from asi_evolve.runner import _latest_node_summary
    pipeline = MagicMock(spec=[])  # no `database` attribute
    assert _latest_node_summary(pipeline) is None


def test_run_options_has_cognition_auto_add():
    """RunOptions should expose the new flag with default False."""
    from asi_evolve.runner import RunOptions
    # Build a minimal valid RunOptions; cognition_auto_add is the focus
    opts = RunOptions(
        name="unit",
        problem=Path("."),
        initial_program=Path("."),
        evaluator=Path("."),
    )
    assert hasattr(opts, "cognition_auto_add")
    assert opts.cognition_auto_add is False
    # Explicit set
    opts2 = RunOptions(
        name="unit",
        problem=Path("."),
        initial_program=Path("."),
        evaluator=Path("."),
        cognition_auto_add=True,
    )
    assert opts2.cognition_auto_add is True


def test_cli_accepts_cognition_auto_add_flag():
    """Smoke-test that `--cognition-auto-add` parses cleanly via the
    real argparse path. We mock the run path so we don't need a real
    config + initial_program etc."""
    from asi_evolve.cli import _build_parser
    parser = _build_parser()
    # Just check the flag is recognized
    args = parser.parse_args(["--cognition-auto-add", "--provider", "minimax",
                               "--model", "MiniMax-M3", "--problem", "p.md",
                               "--initial", "i.py", "--evaluator", "e.py"])
    assert args.cognition_auto_add is True
    # And default
    args2 = parser.parse_args(["--provider", "minimax", "--model", "MiniMax-M3",
                                "--problem", "p.md", "--initial", "i.py",
                                "--evaluator", "e.py"])
    assert args2.cognition_auto_add is False


def test_stop_reason_has_reason_attribute():
    """Regression for v0.1.11 → v0.1.12 bug: serve.py accessed
    `stop_reason.kind` but the real attribute is `stop_reason.reason`.
    Without this test, the bug only shows up at runtime once a run
    completes — too late."""
    from asi_evolve.runner import StopReason
    sr = StopReason(reason="max_rounds", detail="completed 4 of 4 rounds")
    assert sr.reason == "max_rounds"
    assert sr.detail == "completed 4 of 4 rounds"
    assert hasattr(sr, "reason")
    assert not hasattr(sr, "kind"), (
        "StopReason used to have .kind? Update serve.py to match."
    )
    # And str() format that the CLI prints
    assert str(sr) == "max_rounds: completed 4 of 4 rounds"


def test_append_cognition_item_creates_file_when_missing(tmp_path):
    """The function should create cognition.json on first call,
    matching the format Cognition._save() writes."""
    from asi_evolve.runner import _append_cognition_item
    target = tmp_path / "cognition_data"
    _append_cognition_item(
        storage_dir=target,
        content="Switch to built-in max() for clarity.",
        title="Round 1 insight",
        node_name="alpha_fix",
        score=1.0,
    )
    assert (target / "cognition.json").exists()
    data = json.loads((target / "cognition.json").read_text())
    assert "items" in data
    assert len(data["items"]) == 1
    item = next(iter(data["items"].values()))
    assert item["content"] == "Switch to built-in max() for clarity."
    assert item["source"] == "auto/Analyzer"
    assert item["metadata"]["title"] == "Round 1 insight"
    assert item["metadata"]["node_name"] == "alpha_fix"
    assert item["metadata"]["score"] == 1.0
    assert data["next_int_id"] == 1


def test_append_cognition_item_appends_to_existing_file(tmp_path):
    """Multiple calls should append without overwriting prior items.
    This is what makes the auto-add actually work in a live run."""
    from asi_evolve.runner import _append_cognition_item
    target = tmp_path / "cognition_data"
    _append_cognition_item(target, "Round 1 insight text.", "Round 1", "n1", 0.5)
    _append_cognition_item(target, "Round 2 insight text.", "Round 2", "n2", 1.0)
    _append_cognition_item(target, "Round 3 insight text.", "Round 3", "n3", 0.8)
    data = json.loads((target / "cognition.json").read_text())
    assert len(data["items"]) == 3
    assert data["next_int_id"] == 3
    # Each item has unique uuid + int id
    uuids = list(data["items"].keys())
    assert len(set(uuids)) == 3
    int_ids = [item["metadata"]["chunk_index"] for item in data["items"].values()]
    assert sorted(int_ids) == [0, 1, 2]
    # And bidirectional map is consistent
    for uuid_str, int_id in data["str_to_int"].items():
        assert data["int_to_str"][str(int_id)] == uuid_str


def test_append_cognition_item_handles_corrupt_file(tmp_path):
    """If cognition.json exists but is corrupt, we should overwrite
    cleanly with a fresh state — not crash the run."""
    from asi_evolve.runner import _append_cognition_item
    target = tmp_path / "cognition_data"
    target.mkdir(parents=True, exist_ok=True)
    (target / "cognition.json").write_text("not valid json {{{")
    _append_cognition_item(target, "Fresh item.", "Round 1", "n1", 1.0)
    data = json.loads((target / "cognition.json").read_text())
    assert len(data["items"]) == 1
    assert data["next_int_id"] == 1
