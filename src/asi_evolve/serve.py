"""asi-evolve --serve Flask dashboard.

Live-monitoring companion to `asi-run`. Polls the runner's state every 2
seconds and renders a single-page dashboard with current status, top
candidates, history timeline, and a stop button.

Routes:
    GET  /                           - HTML dashboard
    GET  /api/run/<id>/status        - current state JSON
    GET  /api/run/<id>/best          - top-N candidates JSON
    GET  /api/run/<id>/history       - per-round timeline JSON
    GET  /api/run/<id>/cognition     - current cognition store JSON
    GET  /api/run/<id>/stop          - soft-stop the run
    GET  /api/runs                   - list of all runs JSON
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from threading import Thread

from flask import Flask, jsonify, render_template, request


def create_app(runner, run_dir: Path) -> Flask:
    """Build the Flask app bound to a runner instance."""
    app = Flask(
        __name__,
        template_folder=str(Path(__file__).parent / "templates"),
        static_folder=str(Path(__file__).parent / "static"),
    )
    app.config["runner"] = runner
    app.config["run_dir"] = run_dir
    app.config["run_id"] = runner.opts.name if runner else "default"

    @app.route("/")
    def index():
        return render_template("index.html", run_id=app.config["run_id"])

    @app.route("/api/run/<run_id>/status")
    def status(run_id):
        r = app.config["runner"]
        opts = r.opts
        return jsonify({
            "run_id": run_id,
            "name": opts.name,
            "provider": opts.provider,
            "model": opts.model,
            "round": "running" if r._stop_requested is False else "stopping",
            "max_rounds": opts.max_rounds,
            "best_score": getattr(r, "_last_best_score", None),
            "last_score": getattr(r, "_last_score", None),
            "elapsed_seconds": time.time() - getattr(r, "_start_time", time.time()),
            "stop_requested": r._stop_requested,
        })

    @app.route("/api/run/<run_id>/best")
    def best(run_id):
        # Pull the best candidate from disk (more reliable than the in-memory
        # pipeline reference, which the runner doesn't keep around).
        best_dir = Path(app.config["run_dir"]) / "experiments" / run_id / "steps" / "best"
        candidates = []
        if best_dir.exists():
            for step_dir in sorted(best_dir.iterdir(), reverse=True):
                code_path = step_dir / "code"
                meta_path = step_dir / "metadata.json"
                if not code_path.exists():
                    continue
                try:
                    code = code_path.read_text()
                    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
                    candidates.append({
                        "name": step_dir.name,
                        "code": code,
                        "score": meta.get("score"),
                        "motivation": (meta.get("motivation") or "")[:400],
                    })
                    break  # just the latest-best for now
                except Exception:
                    pass
        return jsonify({"candidates": candidates})

    @app.route("/api/run/<run_id>/history")
    def history(run_id):
        # Upstream writes step dirs at steps/step_0_initial/, steps/step_1/, etc.
        # Each contains code, results.json, eval.log. We pull score + name from
        # results.json (which is the eval-script's output) and short-prefix the
        # step_dir name to extract the round number.
        steps_dir = Path(app.config["run_dir"]) / "experiments" / run_id / "steps"
        history = []
        if not steps_dir.exists():
            return jsonify({"history": []})

        for step_dir in sorted(steps_dir.iterdir()):
            if not step_dir.is_dir():
                continue

            # Pull round from the directory name: "step_0_initial" -> 0, "step_3" -> 3
            step_num: int | None = None
            name = step_dir.name
            if name.startswith("step_"):
                tail = name[len("step_"):]
                digits = ""
                for ch in tail:
                    if ch.isdigit():
                        digits += ch
                    else:
                        break
                if digits:
                    try:
                        step_num = int(digits)
                    except ValueError:
                        pass

            # Build the row from whatever the runner wrote
            row: dict = {"round": step_num, "name": name, "metadata": {}}
            results_path = step_dir / "results.json"
            if results_path.exists():
                try:
                    res = json.loads(results_path.read_text())
                    row["metadata"] = res
                    row["score"] = res.get("score")
                except Exception:
                    pass

            # Skip the steps/best mirror — only show real rounds
            if name.startswith("step_") and step_num is not None:
                history.append(row)

        return jsonify({"history": history})

    @app.route("/api/run/<run_id>/cognition")
    def cognition(run_id):
        cog_dir = Path(app.config["run_dir"]) / "experiments" / run_id / "cognition_data"
        items = []
        if cog_dir.exists():
            for f in sorted(cog_dir.glob("cognition_*.json")):
                try:
                    items.append(json.loads(f.read_text()))
                except Exception:
                    pass
        return jsonify({"items": items, "count": len(items)})

    @app.route("/api/run/<run_id>/stop")
    def stop(run_id):
        r = app.config["runner"]
        r.request_stop()
        return jsonify({"stop_requested": True})

    @app.route("/api/runs")
    def list_runs():
        runs_dir = Path(app.config["run_dir"])
        runs = []
        if runs_dir.exists():
            exp_root = runs_dir / "experiments"
            if exp_root.exists():
                for exp_dir in sorted(exp_root.iterdir()):
                    if exp_dir.is_dir():
                        runs.append({
                            "name": exp_dir.name,
                            "created_at": exp_dir.stat().st_mtime,
                        })
        return jsonify({"runs": runs})

    return app


def start_dashboard_thread(runner, host: str, port: int, run_dir: Path) -> Thread:
    """Boot the dashboard in a daemon thread. Returns the thread."""
    app = create_app(runner, run_dir)

    def run():
        # Silence werkzeug's per-request access logs. The user's console
        # gets flooded with `127.0.0.1 - GET /api/...` lines from the
        # dashboard's 2s polling. Errors still log normally because we
        # only touch the access-log handler, not the error handler.
        import logging
        logging.getLogger("werkzeug").setLevel(logging.ERROR)
        app.run(host=host, port=port, debug=False, use_reloader=False, threaded=True)

    t = Thread(target=run, daemon=True)
    t.start()
    # Give Flask a moment to bind the port
    time.sleep(0.5)
    return t
