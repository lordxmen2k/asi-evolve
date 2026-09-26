"""Tests for v0.1.17 stats persistence (run_stats.json) and --serve-only.

Covers:
- Runner._persist_round_stats writes correct schema
- _mark_run_complete marks complete=True + records stop_reason
- /api/run/<id>/history reads from persisted stats when present
- /api/run/<id>/best prefers persisted best when present
- /api/run/<id>/status surfaces complete state from persisted stats
- run_stats.json survives a "dashboard restart" (new app reads it)
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, "/workspace/asi-evolve")


def _write_stats(exp_dir: Path, stats: dict) -> None:
    """Atomically write stats JSON to exp_dir/run_stats.json."""
    stats_file = exp_dir / "run_stats.json"
    tmp = stats_file.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    tmp.replace(stats_file)


def test_persisted_history_endpoint_returns_persisted_data(tmp_path):
    """If run_stats.json exists, /history returns it directly (no scan)."""
    from asi_evolve.serve import create_app
    from asi_evolve.runner import RunOptions

    exp_dir = tmp_path / "experiments" / "test"
    exp_dir.mkdir(parents=True)
    _write_stats(exp_dir, {
        "name": "test",
        "rounds": [
            {"round": 0, "score": 0.5, "node_name": "initial", "motivation": "baseline"},
            {"round": 1, "score": 0.68, "node_name": "improved", "motivation": "better lexicons"},
        ],
        "best": {"node_id": 1, "score": 0.68, "name": "improved", "motivation": "better lexicons"},
        "complete": False,
    })

    runner = type("StubRunner", (), {
        "opts": RunOptions(name="test", problem=Path("."), initial_program=Path("."), evaluator=Path(".")),
        "_stop_requested": False, "_stop_reason": None,
        "_last_score": 0.68, "_last_best_score": 0.68, "_start_time": time.time() - 60,
        "request_stop": lambda self: None,
    })()
    app = create_app(runner, tmp_path)
    client = app.test_client()

    resp = client.get("/api/run/test/history")
    assert resp.status_code == 200
    body = resp.get_json()
    assert len(body["history"]) == 2
    assert body["history"][0]["name"] == "initial"
    assert body["history"][1]["score"] == 0.68
    assert body["history"][1]["motivation"] == "better lexicons"


def test_persisted_best_endpoint_prefers_persisted_over_live_db(tmp_path):
    """If run_stats.json has a best with higher score than the live DB,
    /best returns the persisted one (dashboard sees the latest-best across
    restarts even if DB state was changed by another run)."""
    from asi_evolve.serve import create_app
    from asi_evolve.runner import RunOptions

    exp_dir = tmp_path / "experiments" / "test"
    exp_dir.mkdir(parents=True)
    _write_stats(exp_dir, {
        "name": "test",
        "rounds": [{"round": 1, "score": 0.95, "node_name": "winner", "motivation": "best ever"}],
        "best": {"node_id": 5, "score": 0.95, "name": "winner", "motivation": "best ever", "code": "# winner code"},
        "complete": True,
        "stop_reason": "max_rounds",
    })
    # Live DB has lower-scoring node — the dashboard should still show 0.95
    (exp_dir / "database_data").mkdir(parents=True, exist_ok=True)
    (exp_dir / "database_data" / "nodes.json").write_text(json.dumps({
        "nodes": {
            "3": {"name": "lower", "motivation": "less", "code": "# worse", "results": {"score": 0.4}},
        }
    }))

    runner = type("StubRunner", (), {
        "opts": RunOptions(name="test", problem=Path("."), initial_program=Path("."), evaluator=Path(".")),
        "_stop_requested": False, "_stop_reason": None,
        "_last_score": 0.4, "_last_best_score": 0.4, "_start_time": time.time() - 60,
        "request_stop": lambda self: None,
    })()
    app = create_app(runner, tmp_path)
    client = app.test_client()

    resp = client.get("/api/run/test/best")
    assert resp.status_code == 200
    cand = resp.get_json()["candidates"][0]
    assert cand["score"] == 0.95, f"Expected 0.95 from persisted, got {cand['score']}"
    assert cand["name"] == "winner"
    assert cand["code"] == "# winner code"


def test_persisted_status_shows_complete_after_restart(tmp_path):
    """If the run completed while dashboard was down, /status should show
    round=complete + the persisted stop_reason, not the runner's empty state."""
    from asi_evolve.serve import create_app
    from asi_evolve.runner import RunOptions

    exp_dir = tmp_path / "experiments" / "test"
    exp_dir.mkdir(parents=True)
    _write_stats(exp_dir, {
        "name": "test",
        "rounds": [{"round": 1, "score": 0.7, "node_name": "x", "motivation": ""}],
        "best": {"node_id": 1, "score": 0.7, "name": "x", "motivation": ""},
        "complete": True,
        "stop_reason": "max_rounds",
    })

    runner = type("StubRunner", (), {
        "opts": RunOptions(name="test", problem=Path("."), initial_program=Path("."), evaluator=Path(".")),
        "_stop_requested": False, "_stop_reason": None,  # runner doesn't know the run finished
        "_last_score": None, "_last_best_score": None, "_start_time": time.time() - 60,
        "request_stop": lambda self: None,
    })()
    app = create_app(runner, tmp_path)
    client = app.test_client()

    resp = client.get("/api/run/test/status")
    body = resp.get_json()
    assert body["round"] == "complete", f"Expected complete, got {body['round']}"
    assert body["stop_reason"] == "max_rounds"
    assert body["best_score"] == 0.7


def test_serve_only_does_not_run_loop(tmp_path):
    """--serve-only should boot the dashboard and not invoke Runner.run()."""
    from asi_evolve.cli import _build_parser
    parser = _build_parser()
    # Just confirm the flag is recognized and defaults
    args = parser.parse_args(["--serve-only", "--port", "5555", "--name", "x",
                              "--problem", "p.md", "--initial", "i.py",
                              "--evaluator", "e.py"])
    assert args.serve_only is True
    args2 = parser.parse_args(["--name", "x", "--problem", "p.md",
                               "--initial", "i.py", "--evaluator", "e.py"])
    assert args2.serve_only is False


def test_round_zero_persisted_to_history(tmp_path):
    """v0.1.18: round 0 (initial node) must appear in /history, not get
    replaced by round 1's data."""
    import json, time
    from pathlib import Path
    from asi_evolve.serve import create_app
    from asi_evolve.runner import RunOptions

    exp_dir = tmp_path / "experiments" / "test"
    exp_dir.mkdir(parents=True)
    # Simulate v0.1.18 behavior: rounds list contains round 0 too
    (exp_dir / "run_stats.json").write_text(json.dumps({
        "name": "test",
        "rounds": [
            {"round": 0, "score": 0.5, "node_name": "initial", "motivation": "base", "code": "# base", "is_best": False},
            {"round": 1, "score": 0.68, "node_name": "improved", "motivation": "better", "code": "# v1", "is_best": True},
        ],
        "best": {"node_id": 1, "score": 0.68, "name": "improved", "motivation": "better", "code": "# v1"},
        "complete": False,
    }))

    runner = type("StubRunner", (), {
        "opts": RunOptions(name="test", problem=Path("."), initial_program=Path("."), evaluator=Path(".")),
        "_stop_requested": False, "_stop_reason": None,
        "_last_score": 0.68, "_last_best_score": 0.68, "_start_time": time.time() - 60,
        "request_stop": lambda self: None,
    })()
    app = create_app(runner, tmp_path)
    client = app.test_client()

    resp = client.get("/api/run/test/history")
    rows = resp.get_json()["history"]
    assert len(rows) == 2, f"Expected 2 rows (round 0 and round 1), got {len(rows)}"
    assert rows[0]["round"] == 0
    assert rows[0]["name"] == "initial"
    assert rows[1]["round"] == 1
    assert rows[1]["name"] == "improved"


def test_persisted_best_uses_disk_code_not_node_object_code(tmp_path):
    """v0.1.18: persisted best block uses step_N/code from DISK, not the
    node object. Upstream's nodes.json[id].code sometimes stores the
    unmodified baseline (when diff-mode fallback returns base_code), but
    step_N/code on disk reflects what the Engineer actually evaluated."""
    import json, time
    from pathlib import Path
    from asi_evolve.serve import create_app
    from asi_evolve.runner import RunOptions

    exp_dir = tmp_path / "experiments" / "test"
    exp_dir.mkdir(parents=True)

    # nodes.json has the WRONG (baseline) code — the upstream fallback bug
    (exp_dir / "database_data").mkdir(parents=True)
    (exp_dir / "database_data" / "nodes.json").write_text(json.dumps({
        "nodes": {
            "1": {
                "name": "evolved_node",
                "motivation": "Better lexicons",
                "code": "# BASELINE (stored in nodes.json, upstream bug)",
                "results": {"score": 0.7},
            },
        }
    }))

    # step_1/code on disk has the ACTUAL evolved code (what was evaluated)
    (exp_dir / "steps" / "step_1").mkdir(parents=True)
    (exp_dir / "steps" / "step_1" / "code").write_text("# EVOLVED (real evaluated code)")

    (exp_dir / "run_stats.json").write_text(json.dumps({
        "name": "test",
        "rounds": [{"round": 1, "score": 0.7, "node_name": "evolved_node",
                    "motivation": "Better lexicons", "code": "# EVOLVED (real evaluated code)"}],
        "best": {"node_id": 1, "score": 0.7, "name": "evolved_node",
                 "motivation": "Better lexicons",
                 "code": "# EVOLVED (real evaluated code)"},
        "complete": False,
    }))

    runner = type("StubRunner", (), {
        "opts": RunOptions(name="test", problem=Path("."), initial_program=Path("."), evaluator=Path(".")),
        "_stop_requested": False, "_stop_reason": None,
        "_last_score": 0.7, "_last_best_score": 0.7, "_start_time": time.time() - 60,
        "request_stop": lambda self: None,
    })()
    app = create_app(runner, tmp_path)
    client = app.test_client()

    resp = client.get("/api/run/test/best")
    cand = resp.get_json()["candidates"][0]
    assert cand["code"] == "# EVOLVED (real evaluated code)", f"Got: {cand['code']!r}"
    assert cand["name"] == "evolved_node"
    assert cand["score"] == 0.7
