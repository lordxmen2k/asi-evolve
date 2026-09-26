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
        stop_reason = getattr(r, "_stop_reason", None)
        # Three states: 'running', 'stopping' (user-requested), 'complete' (natural finish)
        if stop_reason is not None:
            round_state = "complete"
        elif r._stop_requested:
            round_state = "stopping"
        else:
            round_state = "running"
        return jsonify({
            "run_id": run_id,
            "name": opts.name,
            "provider": opts.provider,
            "model": opts.model,
            "round": round_state,
            "stop_reason": stop_reason.reason if stop_reason else None,
            "max_rounds": opts.max_rounds,
            "best_score": getattr(r, "_last_best_score", None),
            "last_score": getattr(r, "_last_score", None),
            "elapsed_seconds": time.time() - getattr(r, "_start_time", time.time()),
            "stop_requested": r._stop_requested,
        })

    @app.route("/api/run/<run_id>/best")
    def best(run_id):
        # Pull the best candidate from disk. Framework writes
        #   steps/best/<step_dir>/code         — the candidate code
        #   steps/best/<step_dir>/results.json — eval result
        # We read both; if results.json is missing (eval crashed), we
        # fall back to nodes.json for the score + motivation.
        best_dir = Path(app.config["run_dir"]) / "experiments" / run_id / "steps" / "best"
        candidates = []
        # Build fallback map from database
        score_fallback: dict[str, dict] = {}
        db_path = Path(app.config["run_dir"]) / "experiments" / run_id / "database_data" / "nodes.json"
        if db_path.exists():
            try:
                db = json.loads(db_path.read_text())
                for n in db.get("nodes", {}).values():
                    name = n.get("name", "")
                    if name:
                        score_fallback[name] = n
            except Exception:
                pass

        if best_dir.exists():
            for step_dir in sorted(best_dir.iterdir(), reverse=True):
                code_path = step_dir / "code"
                if not code_path.exists():
                    continue
                try:
                    code = code_path.read_text()
                    meta = {}
                    results_path = step_dir / "results.json"
                    if results_path.exists():
                        try:
                            meta = json.loads(results_path.read_text())
                        except Exception:
                            pass
                    # Fallback to db
                    if not meta and step_dir.name in score_fallback:
                        n = score_fallback[step_dir.name]
                        meta = {
                            "score": (n.get("results") or {}).get("score", 0.0),
                            "motivation": n.get("motivation", ""),
                        }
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
        # Each contains code, results.json (only on successful eval), eval.log.
        # We pull score + name from results.json AND fall back to the
        # database's nodes.json so even failed evals (which skip writing
        # results.json) still show up in the UI with their score=0.0 entry.
        steps_dir = Path(app.config["run_dir"]) / "experiments" / run_id / "steps"
        history = []

        # Build a fallback score + motivation lookup from the database.
        # nodes.json is the canonical store for node properties (motivation,
        # results) and is always written regardless of eval status.
        score_fallback: dict[int, dict] = {}
        db_path = Path(app.config["run_dir"]) / "experiments" / run_id / "database_data" / "nodes.json"
        if db_path.exists():
            try:
                db = json.loads(db_path.read_text())
                for nid_str, n in db.get("nodes", {}).items():
                    try:
                        nid = int(nid_str)
                    except (ValueError, TypeError):
                        continue
                    score_fallback[nid] = {
                        "score": (n.get("results") or {}).get("score"),
                        "motivation": n.get("motivation") or "",
                        "name": n.get("name") or "",
                    }
            except Exception:
                pass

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
            score_found = False
            if results_path.exists():
                try:
                    res = json.loads(results_path.read_text())
                    row["metadata"] = res
                    if "score" in res:
                        row["score"] = res["score"]
                        score_found = True
                except Exception:
                    pass

            # Fallback: pull score + motivation from nodes.json when
            # results.json wasn't written (eval crashed or returned
            # success=False). Also enriches motivation when results.json
            # is present but lacks a motivation field.
            if step_num is not None and step_num in score_fallback:
                fb = score_fallback[step_num]
                if not score_found and fb.get("score") is not None:
                    row["score"] = fb["score"]
                # Always pull motivation from the canonical db entry
                # (results.json sometimes stores motivation under a
                # different key or omits it entirely).
                row["motivation"] = fb.get("motivation") or row.get("motivation", "")

            # Skip the steps/best mirror — only show real rounds
            if name.startswith("step_") and step_num is not None:
                history.append(row)

        return jsonify({"history": history})

    @app.route("/api/run/<run_id>/cognition")
    def cognition(run_id):
        # Cognition store layout: cog_dir/cognition.json (single file, all
        # items in `items` dict) + cog_dir/faiss/{faiss.index,faiss_meta.pkl}.
        # Upstream used per-item `cognition_<uuid>.json` files but our wrapper
        # uses the canonical single-file layout that Cognition._save() writes.
        cog_dir = Path(app.config["run_dir"]) / "experiments" / run_id / "cognition_data"
        items = []
        if cog_dir.exists():
            data_file = cog_dir / "cognition.json"
            if data_file.exists():
                try:
                    data = json.loads(data_file.read_text())
                    items = list(data.get("items", {}).values())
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
        # dashboard's 2s polling.
        #
        # Belt-and-suspenders: we (a) set the level to ERROR so INFO logs
        # are dropped, (b) install a NullHandler on the parent root so
        # even if werkzeug's child logger propagates, no handler emits
        # the lines, and (c) remove the StreamHandler Flask installs on
        # the werkzeug logger so werkzeug's own writes go nowhere.
        # Errors still log normally because root has its own handlers.
        import logging
        wz = logging.getLogger("werkzeug")
        wz.setLevel(logging.ERROR)
        # Remove any handlers Flask installed on the werkzeug logger
        for h in list(wz.handlers):
            wz.removeHandler(h)
        # Add a NullHandler so even if propagation gets weird, no output
        wz.addHandler(logging.NullHandler())
        # Also disable propagation from werkzeug up to root
        wz.propagate = False
        app.run(host=host, port=port, debug=False, use_reloader=False, threaded=True)

    t = Thread(target=run, daemon=True)
    t.start()
    # Give Flask a moment to bind the port
    time.sleep(0.5)
    return t
