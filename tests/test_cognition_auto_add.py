"""Tests for the --cognition-auto-add feature.

Covers the helper that extracts an Analyzer summary from the latest
pipeline node (used by Runner.run()'s auto-add hook) plus the
RunOptions field wiring and CLI flag.

These are pure-Python unit tests — no LLM calls, no FAISS rebuilds.
"""
from __future__ import annotations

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
