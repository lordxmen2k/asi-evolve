"""Example 6 — Resilient run on a flaky provider (v0.1.4+).

================================================================================
WHAT THIS DEMONSTRATES
================================================================================

When your provider is flaky or rate-limited (MiniMax-M3 at peak hours,
a local model server that OOMs, etc.), the default retry policy can
burn hours on dead network. Three knobs prevent that:

  --inter-call-delay SECONDS
        Sleep N seconds AFTER each successful LLM call.
        (Separate from per-call retry-delay, which is between RETRIES of
        the same call.) Helps throttle rate limits.

  --max-consecutive-connection-failures N
        Circuit breaker. Stops the run after N consecutive
        APIConnectionError steps instead of burning the round budget
        on dead network. Default 3.

  --request-timeout SECONDS
        Per-call read timeout. Each provider has a default
        (MiniMax=240s, Anthropic=600s, local=60s) but you can override.

================================================================================
USAGE
================================================================================

    export MINIMAX_API_KEY=sk-...

    python examples/06_resilient_run.py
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
        name="example-06-resilient",
        problem=demo / "input.md",
        initial_program=demo / "initial_program",
        evaluator=demo / "evaluator.py",
        eval_script=demo / "eval.sh",
        provider="minimax",
        base_url="https://api.minimax.io/v1",
        api_key=api_key,
        model="MiniMax-M3",
        # v0.1.4 resilience knobs:
        inter_call_delay_seconds=3.0,        # 3s between successful calls
        max_consecutive_connection_failures=2,  # stop after 2 dead attempts
        request_timeout=240,                 # 4min per call
        # Normal stop conditions:
        max_rounds=30,
        plateau=5,
        max_hours=8.0,
        output_dir=Path("./runs/example-06-resilient"),
    )

    reason = Runner(options).run()
    print(f"[example-06] stopped: {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
