"""Example 1 — Quickstart: smallest possible run, library import.

================================================================================
WHAT THIS DEMONSTRATES
================================================================================

The shortest path to running asi-evolve programmatically (no shell-out):
  1. Build a RunOptions with three file paths + provider info.
  2. Pass it to Runner(...).run().
  3. Read the StopReason and the winner out of the run directory.

We use the bundled circle_packing_demo that ships inside the wheel, so a
fresh `pip install asi-evolve` is enough to run this end-to-end with
zero additional setup.

================================================================================
USAGE
================================================================================

    export MINIMAX_API_KEY=sk-...

    python examples/01_quickstart.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from asi_evolve.runner import Runner, RunOptions


def main() -> int:
    # Bundled demo ships inside the installed wheel
    import asi_evolve
    demo = Path(asi_evolve.__file__).parent / "_vendor" / "ASI_Evolve" / "experiments" / "circle_packing_demo"

    api_key = os.environ.get("MINIMAX_API_KEY", "")
    if not api_key:
        print("Set MINIMAX_API_KEY first.", file=sys.stderr)
        return 2

    options = RunOptions(
        name="example-01-quickstart",
        problem=demo / "input.md",
        initial_program=demo / "initial_program",
        evaluator=demo / "evaluator.py",
        eval_script=demo / "eval.sh",
        cognition=demo / "init_cognition.py",  # optional, the wrapper chunks it
        provider="minimax",
        base_url="https://api.minimax.io/v1",
        api_key=api_key,
        model="MiniMax-M3",
        max_rounds=1,                          # 1 round = quick smoke test
        max_consecutive_connection_failures=3,
        output_dir=Path("./runs/example-01-quickstart"),
    )

    reason = Runner(options).run()
    print(f"[example-01] stopped: {reason}")
    print(f"[example-01] results in: {options.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
