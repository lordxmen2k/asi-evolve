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
        assert body["candidates"] == []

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
