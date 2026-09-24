"""Example 1 — Quickstart: evolve a circle-packing for 26 circles in a unit square.

================================================================================
WHAT THIS DEMONSTRATES
================================================================================

The minimum surface area needed to run asi-evolve programmatically:

  1. Drop the vendored `Pipeline` and call our Runner directly (no shell-out).
  2. Use the bundled circle_packing_demo as the problem (it ships with the
     wheel so a fresh install is fully self-contained).
  3. Read out the best candidate at the end.

This is the pattern you'll use any time you want asi-evolve as a library rather
than a CLI: import `Runner`, build a `RunOptions`, call `runner.run()`, then
inspect the result.

================================================================================
WHEN TO USE THIS
================================================================================

Use this pattern when:
  * You're embedding asi-evolve inside a larger application (notebook, web app,
    scheduled job).
  * You need programmatic access to the winner / history / per-round telemetry.
  * You want to A/B different stop conditions without rewriting the wrapper
    each time.

Don't use this when:
  * You just want a one-off experiment from the shell — use the `asi-run` CLI
    instead.

================================================================================
EXPECTED OUTPUT
================================================================================

  [asi-evolve] starting run 'example-quickstart'
  [asi-evolve] provider=minimax model=MiniMax-M3
  [2026-09-24 ...] [INFO] === Step 1 ===
  [2026-09-24 ...] [INFO] [Researcher] Generated: <some-name>
  [2026-09-24 ...] [INFO] [Engineer] Eval score: <real-number>
  [asi-evolve] stopped: max_rounds: completed 1 of 1 rounds

A `StopReason` is returned, plus a `runs/example-quickstart-<ts>/experiments/<n>/`
directory with `pipeline_state.json`, `steps/step_N/code`, `steps/step_N/results.json`,
and the candidate's score at every step.

================================================================================
COMMON PITFALLS
================================================================================

  * PITFALL: max_rounds=0 ends the loop before any work happens.
    FIX: Set --max-rounds to at least 1.

  * PITFALL: Setting --api-key but forgetting to set --base-url.
    FIX: Either pass --base-url explicitly, or let detect_provider() figure it
         out from the key prefix (OpenAI = api.openai.com, Minimax = api.minimax.io).

  * PITFALL: Eval script paths break when the wrapper changes directory.
    FIX: Always pass absolute paths to --eval-script (the framework changes
         cwd per step). The shell wrapper resolves the evaluator.py file at
         each invocation.

  * PITFALL: A weak evaluator returns the same score for every candidate.
    FIX: Check `eval_signal_check()` after 5+ evals. See example 03.

================================================================================
BEFORE RUNNING
================================================================================

    pip install asi-evolve[serve]

If you want the web dashboard for live monitoring:

    pip install asi-evolve[serve]

================================================================================
USAGE
================================================================================

From a checkout of the asi-evolve repo, with the MiniMax API key in your env:

    export MINIMAX_API_KEY=sk-...

    python examples/01_quickstart.py
"""
from __future__ import annotations

import os
from pathlib import Path

from asi_evolve.runner import Runner, RunOptions


def main() -> int:
    # Path to the bundled circle_packing_demo. This ships inside the wheel so
    # a `pip install asi-evolve` brings it along automatically.
    vendor_root = Path(asi_evolve_module_path()) / "_vendor" / "ASI_Evolve"
    demo = vendor_root / "experiments" / "circle_packing_demo"

    # Required inputs (kronos-finance-style fail-fast: validate before launching).
    for p in (demo / "input.md", demo / "initial_program", demo / "evaluator.py"):
        if not p.exists():
            print(f"asi-evolve: bundled demo file missing: {p}", flush=True)
            return 2

    options = RunOptions(
        name="example-quickstart",
        problem=demo / "input.md",
        initial_program=demo / "initial_program",
        evaluator=demo / "evaluator.py",
        eval_script=demo / "eval.sh",
        provider="minimax",
        base_url="https://api.minimax.io/v1",
        api_key=os.environ.get("MINIMAX_API_KEY", ""),
        model="MiniMax-M3",
        max_rounds=1,
        max_tokens=32768,
        thinking_effort="low",     # cheap + fast for the smoke case
        output_dir=Path("./runs") / "example-quickstart",
    )

    if not options.api_key:
        print("asi-evolve: set MINIMAX_API_KEY before running.", flush=True)
        return 2

    runner = Runner(options)
    reason = runner.run()

    print()
    print(f"[asi-evolve] stopped: {reason}", flush=True)
    print(f"[asi-evolve] run directory: {options.output_dir}", flush=True)
    return 0


def asi_evolve_module_path() -> Path:
    """Resolve the path to the asi_evolve package on disk."""
    import asi_evolve
    return Path(asi_evolve.__file__).parent


if __name__ == "__main__":
    raise SystemExit(main())
