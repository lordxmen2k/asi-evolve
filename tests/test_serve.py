"""Test the --serve Flask dashboard end-to-end.

Boots the dashboard with a stubbed runner (no real LLM calls), then hits every
JSON endpoint with an in-process Flask test client and asserts:
  * Every route returns 200.
  * The / page returns HTML with the right template markers.
  * The status JSON has the expected keys.
"""
import json
import time
from pathlib import Path

import pytest

from asi_evolve.serve import create_app
from asi_evolve.runner import Runner, RunOptions


@pytest.fixture
def stub_runner():
    """A runner we control: it'll be in 'idle' state with predictable status."""
    return Runner(RunOptions(
        name="dashboard-test",
        problem=Path("/tmp/x.md"),
        initial_program=Path("/tmp/x.py"),
        evaluator=Path("/tmp/x.py"),
        output_dir=Path("./runs/dashboard-test"),
    ))


@pytest.fixture
def app(stub_runner, tmp_path):
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "experiments" / "dashboard-test").mkdir(parents=True, exist_ok=True)
    return create_app(stub_runner, tmp_path)


@pytest.fixture
def client(app):
    return app.test_client()


class TestDashboardRoutes:
    def test_index_returns_html(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert b"<!doctype html>" in r.data or b"<!DOCTYPE html>" in r.data
        assert b"asi-evolve" in r.data
        assert b"dashboard-test" in r.data   # the run id is rendered

    def test_status_returns_json(self, client):
        r = client.get("/api/run/dashboard-test/status")
        assert r.status_code == 200
        body = r.get_json()
        assert body["run_id"] == "dashboard-test"
        assert body["name"] == "dashboard-test"
        assert body["provider"] == "minimax"
        assert body["max_rounds"] == 50
        assert body["stop_requested"] is False
        assert "elapsed_seconds" in body

    def test_best_returns_json_with_empty_when_no_candidates(self, client):
        r = client.get("/api/run/dashboard-test/best")
        assert r.status_code == 200
        body = r.get_json()
        assert "candidates" in body
        # v0.1.16: returns a single placeholder candidate rather than an empty
        # list, so the dashboard always has something to render.
        assert isinstance(body["candidates"], list)
        assert len(body["candidates"]) == 1
        assert body["candidates"][0]["score"] is None

    def test_history_returns_json(self, client):
        r = client.get("/api/run/dashboard-test/history")
        assert r.status_code == 200
        body = r.get_json()
        assert "history" in body
        assert isinstance(body["history"], list)

    def test_cognition_returns_json(self, client):
        r = client.get("/api/run/dashboard-test/cognition")
        assert r.status_code == 200
        body = r.get_json()
        assert "items" in body
        assert "count" in body

    def test_stop_triggers_request_stop(self, client, stub_runner):
        assert stub_runner._stop_requested is False
        r = client.get("/api/run/dashboard-test/stop")
        assert r.status_code == 200
        body = r.get_json()
        assert body["stop_requested"] is True
        assert stub_runner._stop_requested is True

    def test_runs_list(self, client, tmp_path):
        r = client.get("/api/runs")
        assert r.status_code == 200
        body = r.get_json()
        assert "runs" in body


class TestDashboardAssets:
    def test_static_css_served(self, client):
        r = client.get("/static/css/dashboard.css")
        assert r.status_code == 200
        # Sanity: should contain CSS, not HTML
        assert b"." in r.data and b"{" in r.data

    def test_static_js_served(self, client):
        r = client.get("/static/js/dashboard.js")
        assert r.status_code == 200
        # Sanity: should contain JS markers
        assert b"function" in r.data or b"=>" in r.data or b"const" in r.data


class TestDashboardWithRealisticData:
    """Test with a populated experiment folder so history/cognition have content."""

    def test_history_reads_results_json(self, tmp_path):
        # Real upstream writes step_0_initial, step_1, etc with results.json inside.
        # Build a fake experiment with one real step + a "best" mirror.
        exp = tmp_path / "experiments" / "fake"
        step = exp / "steps" / "step_1"
        step.mkdir(parents=True, exist_ok=True)
        (step / "results.json").write_text(json.dumps({
            "score": 2.3,
            "eval_score": 2.3,
            "success": True,
        }))

        # The "best" mirror should be ignored (no round number suffix)
        best = exp / "steps" / "best" / "step_0_initial"
        best.mkdir(parents=True, exist_ok=True)

        from asi_evolve.runner import Runner, RunOptions
        r = Runner(RunOptions(
            name="fake",
            problem=Path("/tmp/x.md"),
            initial_program=Path("/tmp/x.py"),
            evaluator=Path("/tmp/x.py"),
        ))
        app = create_app(r, tmp_path)
        c = app.test_client()
        resp = c.get("/api/run/fake/history")
        assert resp.status_code == 200
        body = resp.get_json()
        # Only step_1 should be present; best mirror is excluded
        assert len(body["history"]) == 1
        assert body["history"][0]["round"] == 1
        assert body["history"][0]["metadata"]["score"] == 2.3

    def test_history_reads_step_0_initial(self, tmp_path):
        # Upstream also writes "step_0_initial" — the round=0 baseline step
        exp = tmp_path / "experiments" / "fake"
        step = exp / "steps" / "step_0_initial"
        step.mkdir(parents=True, exist_ok=True)
        (step / "results.json").write_text(json.dumps({"score": 0.96, "success": True}))

        from asi_evolve.runner import Runner, RunOptions
        r = Runner(RunOptions(
            name="fake",
            problem=Path("/tmp/x.md"),
            initial_program=Path("/tmp/x.py"),
            evaluator=Path("/tmp/x.py"),
        ))
        app = create_app(r, tmp_path)
        c = app.test_client()
        resp = c.get("/api/run/fake/history")
        body = resp.get_json()
        assert len(body["history"]) == 1
        assert body["history"][0]["round"] == 0
        assert body["history"][0]["name"] == "step_0_initial"


def test_best_endpoint_reads_motivation_from_nodes_by_id(tmp_path):
    """Regression for v0.1.14 bug: Best Candidate panel showed (no motivation)
    because /api/run/<id>/best looked up the DB by step_dir.name (e.g. 'step_1')
    but node names in DB are like 'handle_empty_and_use_builtin_max'. The
    lookup never matched, so the fallback never fired, and motivation stayed
    empty even though nodes.json had it.

    Fix: parse the integer node id out of the step dir name and lookup by id.
    """
    import json
    from pathlib import Path
    from asi_evolve.serve import create_app
    from asi_evolve.runner import RunOptions
    import time

    run_dir = tmp_path
    exp_dir = run_dir / "experiments" / "serve_test"
    best_dir = exp_dir / "steps" / "best" / "step_1"
    best_dir.mkdir(parents=True, exist_ok=True)
    (best_dir / "code").write_text("def find_max(nums):\n    if not nums:\n        return None\n    return max(nums)\n")
    (best_dir / "results.json").write_text(json.dumps({"score": 1.0}))  # no motivation here
    db_dir = exp_dir / "database_data"
    db_dir.mkdir(parents=True, exist_ok=True)
    (db_dir / "nodes.json").write_text(json.dumps({
        "nodes": {
            "1": {
                "name": "handle_empty_and_use_builtin_max",
                "motivation": "Switch to built-in max() with empty-list guard.",
                "results": {"score": 1.0},
            },
        }
    }))

    runner = type("StubRunner", (), {
        "opts": RunOptions(name="serve_test", problem=Path("."), initial_program=Path("."), evaluator=Path(".")),
        "_stop_requested": False,
        "_stop_reason": None,
        "_last_score": 1.0, "_last_best_score": 1.0,
        "_start_time": time.time(),
        "request_stop": lambda self: None,
    })()
    app = create_app(runner, run_dir)
    client = app.test_client()
    resp = client.get("/api/run/serve_test/best")
    assert resp.status_code == 200
    body = resp.get_json()
    assert len(body["candidates"]) == 1
    cand = body["candidates"][0]
    assert cand["score"] == 1.0
    assert "built-in max()" in cand["motivation"], f"Expected motivation text, got {cand['motivation']!r}"
    assert cand["name"] == "handle_empty_and_use_builtin_max"


def test_best_endpoint_picks_highest_scoring_node(tmp_path):
    """v0.1.16: /best returns the highest-scoring node from nodes.json
    (canonical source of truth) with code read from the matching step_N."""
    import json, time
    from pathlib import Path
    from asi_evolve.serve import create_app
    from asi_evolve.runner import RunOptions

    exp_dir = tmp_path / "experiments" / "test"
    (exp_dir / "steps" / "step_0_initial").mkdir(parents=True)
    (exp_dir / "steps" / "step_0_initial" / "code").write_text("# baseline")
    (exp_dir / "steps" / "step_0_initial" / "results.json").write_text(json.dumps({"score": 0.5}))
    (exp_dir / "steps" / "step_1").mkdir(parents=True)
    (exp_dir / "steps" / "step_1" / "code").write_text("# EVOLVED")
    (exp_dir / "steps" / "step_1" / "results.json").write_text(json.dumps({"score": 0.68}))
    (exp_dir / "database_data").mkdir(parents=True)
    (exp_dir / "database_data" / "nodes.json").write_text(json.dumps({
        "nodes": {
            "0": {"name": "initial", "motivation": "baseline", "code": "# b", "results": {"score": 0.5}},
            "1": {"name": "best_node", "motivation": "won!", "code": "# EVOLVED", "results": {"score": 0.68}},
        }
    }))

    runner = type("StubRunner", (), {
        "opts": RunOptions(name="test", problem=Path("."), initial_program=Path("."), evaluator=Path(".")),
        "_stop_requested": False, "_stop_reason": None,
        "_last_score": 0.68, "_last_best_score": 0.68, "_start_time": time.time() - 60,
        "request_stop": lambda self: None,
    })()
    app = create_app(runner, tmp_path)
    client = app.test_client()
    resp = client.get("/api/run/test/best")
    assert resp.status_code == 200
    cand = resp.get_json()["candidates"][0]
    assert cand["score"] == 0.68, f"Expected 0.68, got {cand['score']}"
    assert cand["name"] == "best_node", f"Expected best_node, got {cand['name']!r}"
    assert "won!" in cand["motivation"]
    assert "EVOLVED" in cand["code"]
