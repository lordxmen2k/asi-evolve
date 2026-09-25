"""Example 7 — Run with the web dashboard for live monitoring.

================================================================================
WHAT THIS DEMONSTRATES
================================================================================

`--serve` spins up a Flask dashboard on localhost:5000 that polls the
runner every 2 seconds and shows:

  * Current best score and step number
  * Per-round timeline (which step improved the score)
  * Live cognition store contents (what the Researcher is reading)
  * A Stop button that soft-stops the run

The dashboard and the runner share the same process. There's no
separate server to start. Open http://localhost:5000 in a browser
while the run is in progress.

================================================================================
USAGE
================================================================================

    export MINIMAX_API_KEY=sk-...

    # CLI:
    asi-run --serve --port 5000 \
        --problem problem.md --initial initial.py --evaluator eval.py \
        --eval-script eval.sh --name my-run --output runs/my-run

    # Or programmatically:
    python examples/07_serve_dashboard.py

Then open http://localhost:5000
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from asi_evolve.runner import Runner, RunOptions


def main() -> int:
    api_key = os.environ.get("MINIMAX_API_KEY", "")
    if not api_key:
        print("Set MINIMAX_API_KEY first.", file=sys.stderr)
        return 2

    import asi_evolve
    demo = Path(asi_evolve.__file__).parent / "_vendor" / "ASI_Evolve" / "experiments" / "circle_packing_demo"

    options = RunOptions(
        name="example-07-dashboard",
        problem=demo / "input.md",
        initial_program=demo / "initial_program",
        evaluator=demo / "evaluator.py",
        eval_script=demo / "eval.sh",
        provider="minimax",
        base_url="https://api.minimax.io/v1",
        api_key=api_key,
        model="MiniMax-M3",
        serve=True,                           # ← enables the dashboard
        port=5000,
        max_rounds=10,
        max_consecutive_connection_failures=3,
        output_dir=Path("./runs/example-07-dashboard"),
    )

    print("[example-07] Dashboard will be at http://localhost:5000")
    reason = Runner(options).run()
    print(f"[example-07] stopped: {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
