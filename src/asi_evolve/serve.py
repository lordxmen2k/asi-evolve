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

    def _load_persisted_stats():
        """Load run_stats.json if present (v0.1.17).

        When present, this is the canonical snapshot of the run — used by
        /status, /best, /history endpoints to give a stable view across
        dashboard restarts. Falls back to None when the run is still in flight
        or the file doesn't exist yet.
        """
        stats_path = (
            Path(app.config["run_dir"])
            / "experiments" / app.config["run_id"] / "run_stats.json"
        )
        if not stats_path.exists():
            return None
        try:
            return json.loads(stats_path.read_text(encoding="utf-8"))
        except Exception:
            return None

    @app.route("/api/run/<run_id>/status")
    def status(run_id):
        r = app.config["runner"]
        opts = r.opts
        # v0.1.17: prefer persisted stats if available so the dashboard
        # shows stable numbers across restarts. Fall back to live runner
        # state for in-flight runs.
        persisted = _load_persisted_stats()
        stop_reason = getattr(r, "_stop_reason", None)
        if stop_reason is not None:
            round_state = "complete"
        elif r._stop_requested:
            round_state = "stopping"
        elif persisted and persisted.get("complete"):
            # Run finished while dashboard was down — show completed state
            round_state = "complete"
            stop_reason = type("SR", (), {"reason": persisted.get("stop_reason", "complete")})()
        else:
            round_state = "running"

        # Best/last score: prefer persisted (stable across restarts)
        best_score = getattr(r, "_last_best_score", None)
        last_score = getattr(r, "_last_score", None)
        if persisted:
            best_block = persisted.get("best") or {}
            if best_block.get("score") is not None and best_score is None:
                best_score = best_block["score"]
            rounds = persisted.get("rounds", [])
            if rounds:
                # Last round's score is the most recent round's score
                last_round = rounds[-1]
                if last_round.get("score") is not None:
                    last_score = last_round["score"]

        return jsonify({
            "run_id": run_id,
            "name": opts.name,
            "provider": opts.provider,
            "model": opts.model,
            "round": round_state,
            "stop_reason": stop_reason.reason if stop_reason else None,
            "max_rounds": opts.max_rounds,
            "best_score": best_score,
            "last_score": last_score,
            "elapsed_seconds": time.time() - getattr(r, "_start_time", time.time()),
            "stop_requested": r._stop_requested,
        })

    @app.route("/api/run/<run_id>/best")
    def best(run_id):
        """Return the current best candidate.

        Strategy (v0.1.16): trust nodes.json (canonical source of truth) for
        name, motivation, and score. Read the candidate code from the matching
        steps/step_N/code file. Sort candidates by mtime (not lex order, so
        step_10 doesn't beat step_2). Show the highest-scoring non-empty entry.

        Falls back to the latest step dir's code if `steps/best/` is missing.
        """
        exp_dir = Path(app.config["run_dir"]) / "experiments" / run_id

        # 1. Load canonical DB
        db_lookup: dict = {}
        db_path = exp_dir / "database_data" / "nodes.json"
        if db_path.exists():
            try:
                db = json.loads(db_path.read_text())
                for nid_str, n in db.get("nodes", {}).items():
                    try:
                        nid = int(nid_str)
                    except (ValueError, TypeError):
                        continue
                    db_lookup[nid] = {
                        "score": (n.get("results") or {}).get("score"),
                        "motivation": n.get("motivation") or "",
                        "name": n.get("name") or "",
                        "code": n.get("code") or "",
                        "id": nid,
                    }
            except Exception:
                pass

        # 2. Find the candidate with the highest non-null score
        best_node = None
        if db_lookup:
            scored = [n for n in db_lookup.values() if n["score"] is not None]
            if scored:
                best_node = max(scored, key=lambda n: n["score"])

        # 3. Read the code for the best node. v0.1.18: prefer the disk file
        # (step_N/code) because that's what the Engineer actually ran the eval
        # against. Upstream's nodes.json[id].code sometimes stores the
        # unmodified baseline (when the diff-mode Researcher fallback returns
        # the base_code), but step_N/code on disk always reflects what was
        # actually evaluated.
        code_text = ""
        if best_node is not None:
            step_dir = exp_dir / "steps" / f"step_{best_node['id']}"
            if (step_dir / "code").exists():
                try:
                    code_text = (step_dir / "code").read_text(encoding="utf-8")
                except Exception:
                    pass
            # Fallback: DB-stored code if disk is missing
            if not code_text and best_node.get("code"):
                code_text = best_node["code"]
            if not code_text:
                # Last resort: latest step dir by mtime
                steps_dir = exp_dir / "steps"
                if steps_dir.exists():
                    candidates = [p for p in steps_dir.iterdir() if p.is_dir()]
                    if candidates:
                        latest = max(candidates, key=lambda p: p.stat().st_mtime)
                        if (latest / "code").exists():
                            try:
                                code_text = (latest / "code").read_text(encoding="utf-8")
                            except Exception:
                                pass

        # 4. v0.1.17: prefer persisted best from run_stats.json if available
        # — gives stable display across dashboard restarts. Live DB is only
        # consulted when persisted stats are missing.
        persisted = _load_persisted_stats()
        persisted_best = (persisted or {}).get("best") or {}
        if persisted_best.get("score") is not None and (
            best_node is None or (best_node.get("score") or 0) < (persisted_best.get("score") or 0)
        ):
            return jsonify({"candidates": [{
                "name": persisted_best.get("name", best_node["name"] if best_node else ""),
                "code": persisted_best.get("code") or code_text,
                "score": persisted_best.get("score"),
                "motivation": (persisted_best.get("motivation") or "")[:400],
            }]})

        # 5. Build the candidate payload
        if best_node is not None:
            cand = {
                "name": best_node["name"],
                "code": code_text,
                "score": best_node["score"],
                "motivation": (best_node["motivation"] or "")[:400],
            }
        elif code_text:
            cand = {
                "name": "(initializing)",
                "code": code_text,
                "score": None,
                "motivation": "",
            }
        else:
            cand = {
                "name": "(no candidate yet)",
                "code": "",
                "score": None,
                "motivation": "",
            }

        return jsonify({"candidates": [cand]})

    @app.route("/api/run/<run_id>/history")
    def history(run_id):
        # v0.1.17: prefer persisted stats from run_stats.json if present.
        # This gives stable per-round data across dashboard restarts. Falls
        # back to scanning step_N/results.json + nodes.json when no
        # persisted stats exist (e.g. older runs, fresh runs in flight).
        persisted = _load_persisted_stats()
        if persisted and persisted.get("rounds"):
            rounds_data = persisted["rounds"]
            history = []
            for r in rounds_data:
                history.append({
                    "round": r.get("round"),
                    "score": r.get("score"),
                    "name": r.get("node_name", ""),
                    "motivation": r.get("motivation", ""),
                    "metadata": r.get("step_metadata", {}),
                    "is_best": r.get("is_best", False),
                    "node_id": r.get("node_id"),
                })
            return jsonify({"history": history})

        # Original path: scan step dirs + nodes.json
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
