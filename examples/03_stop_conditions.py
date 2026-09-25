"""Example 3 — Stop conditions: plateau, max-hours, threshold.

================================================================================
WHAT THIS DEMONSTRATES
================================================================================

asi-evolve has FOUR stop conditions that all fire together (whichever
comes first wins):

  * --plateau N       abort after N consecutive rounds without improvement
  * --max-hours H     abort after H wall-clock hours
  * --threshold T     abort as soon as a candidate reaches score T
  * --max-rounds N    hard cap on rounds (default 50)

A real production run usually combines three:

    --plateau 5 --max-hours 4 --threshold 0.95

This example uses the bundled circle_packing_demo and stops as soon as
either the score plateaus for 2 rounds OR we hit 1 hour.

================================================================================
USAGE
================================================================================

    export MINIMAX_API_KEY=sk-...

    python examples/03_stop_conditions.py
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
        name="example-03-stops",
        problem=demo / "input.md",
        initial_program=demo / "initial_program",
        evaluator=demo / "evaluator.py",
        eval_script=demo / "eval.sh",
        provider="minimax",
        base_url="https://api.minimax.io/v1",
        api_key=api_key,
        model="MiniMax-M3",
        # Stop conditions — first of these to fire wins:
        plateau=2,            # 2 consecutive no-improvement rounds → stop
        max_hours=1.0,        # 1 hour wall clock → stop
        threshold=None,       # (or e.g. 2.5 — stop when score reaches this)
        max_rounds=20,        # hard cap
        max_consecutive_connection_failures=3,
        output_dir=Path("./runs/example-03-stops"),
    )

    reason = Runner(options).run()
    print(f"[example-03] stopped: {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
