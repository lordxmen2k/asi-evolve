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
        r = app.config["runner"]
        # Try to pull best from the vendored pipeline if available
        try:
            best_node = r._pipeline.get_best_node() if r._pipeline else None
        except AttributeError:
            best_node = None
        if best_node is None:
            return jsonify({"candidates": []})
        return jsonify({
            "candidates": [{
                "name": best_node.name,
                "score": best_node.score,
                "motivation": best_node.motivation[:400] if best_node.motivation else "",
                "code": getattr(best_node, "code", ""),
            }],
        })

    @app.route("/api/run/<run_id>/history")
    def history(run_id):
        steps_dir = Path(app.config["run_dir"]) / "experiments" / app.config["run_id"] / "steps"
        history = []
        if steps_dir.exists():
            for step_dir in sorted(steps_dir.iterdir()):
                if not step_dir.is_dir():
                    continue
                try:
                    step_num = int(step_dir.name)
                except ValueError:
                    continue
                meta_path = step_dir / "metadata.json"
                if meta_path.exists():
                    history.append({
                        "round": step_num,
                        "metadata": json.loads(meta_path.read_text()),
                    })
        return jsonify({"history": history})

    @app.route("/api/run/<run_id>/cognition")
    def cognition(run_id):
        cog_dir = Path(app.config["run_dir"]) / "experiments" / app.config["run_id"] / "cognition_data"
        items = []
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
            for exp_dir in sorted((runs_dir / "experiments").iterdir() if (runs_dir / "experiments").exists() else []):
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
        app.run(host=host, port=port, debug=False, use_reloader=False, threaded=True)

    t = Thread(target=run, daemon=True)
    t.start()
    # Give Flask a moment to bind the port
    time.sleep(0.5)
    return t
