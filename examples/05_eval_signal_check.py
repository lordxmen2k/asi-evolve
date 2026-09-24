"""Example 5 — Eval-signal check: detect a weak evaluator before running 50 rounds.

================================================================================
WHAT THIS DEMONSTRATES
================================================================================

The most common failure mode for evolutionary search is a weak evaluator:

  * The eval returns the same score for every candidate.
  * The eval's score range is tiny (<0.05), so the loop can't differentiate
    real improvements from noise.
  * The eval is NaN for every candidate (broken).
  * The eval's variance exceeds its mean (signal-to-noise is poor).

ASI-Evolve upstream trusts the evaluator blindly. The wrapper adds
`eval_signal_check(scores: list[float]) -> EvalSignalReport` — a cheap heuristic
that runs after the first 5-10 evaluations and prints a loud warning if the
signal looks suspicious.

This example simulates the first 5 evaluations of a real run, then runs
the check.

================================================================================
WHEN TO USE THIS
================================================================================

After every successful evolution round, pipe the candidate's score through
`eval_signal_check()`. If the report's `ok` flag is False, fix your evaluator
before the loop burns through another 40 rounds chasing noise.

This is also useful while DEVELOPING an evaluator: run it on whatever your
evaluator returns across a few hand-picked test cases to verify the score has
meaningful spread.

================================================================================
EXPECTED OUTPUT
================================================================================

The example has five test scenarios:

  healthy        -> ok=True
  constant       -> warning: "evaluator returned the same score ..."
  tiny range     -> warning: "score range is 0.0010 (<0.05) ..."
  all NaN        -> warning: "evaluator returned NaN for every candidate ..."
  high variance  -> warning: "score std (...) > mean (...) ..."

================================================================================
COMMON PITFALLS
================================================================================

  * PITFALL: All-NaN. This usually means your evaluator crashed silently.
    FIX: Run your evaluator standalone once with a hand-rolled test candidate
         and read the traceback. The check just flags it; it doesn't fix it.

  * PITFALL: Constant output. This means your evaluator returns 0 or 1 for
             every candidate regardless of input.
    FIX: Check that your evaluator actually USES the candidate's code / params
         somewhere. A common bug is a reference to a stale global rather
         than the candidate's actual content.

  * PITFALL: Tiny range with scores ~0.5 to ~0.55. Real signal, narrow spread.
    FIX: Multiply by 100 or use a different metric that has more headroom.
         The wrapper can't fix this for you.

================================================================================
BEFORE RUNNING
================================================================================

No external deps. Just:

    pip install asi-evolve

================================================================================
USAGE
================================================================================

    python examples/05_eval_signal_check.py
"""
from __future__ import annotations

import math
import sys

from asi_evolve.runner import eval_signal_check, EvalSignalReport


def show(report: EvalSignalReport) -> str:
    if report.ok:
        return "ok=True, no warning"
    return f"warning: {report.warning_message!r}"


def main() -> int:
    print("asi-evolve eval-signal check — five scenarios:")
    print()

    # 1. Healthy signal: real spread, healthy variance
    healthy = [1.0, 1.5, 2.0, 2.5, 3.0]
    r = eval_signal_check(healthy)
    assert r.ok is True, r
    print(f"  healthy       scores={healthy}  ->  {show(r)}")

    # 2. Constant output: every candidate gets the same score
    constant = [1.0, 1.0, 1.0, 1.0, 1.0]
    r = eval_signal_check(constant)
    assert r.ok is False and r.constant_output is True, r
    print(f"  constant      scores={constant}  ->  {show(r)}")

    # 3. Tiny range: scores are real but indistinguishable
    tiny = [1.000, 1.005, 1.010, 1.015, 1.020]
    r = eval_signal_check(tiny)
    assert r.ok is False and r.tiny_range is True, r
    print(f"  tiny range    scores={tiny}  ->  {show(r)}")

    # 4. All NaN: evaluator crashed
    nan = [float("nan")] * 5
    r = eval_signal_check(nan)
    assert r.ok is False and r.all_nan is True, r
    print(f"  all NaN       scores={nan}  ->  {show(r)}")

    # 5. High variance: signal-to-noise bad — wild swings on a near-zero mean
    noisy = [0.01, 0.50, 0.02, 0.40, 0.03]
    r = eval_signal_check(noisy)
    assert r.ok is False, r
    print(f"  noisy         scores={noisy}  ->  {show(r)}")

    # 6. Empty scores: nothing to check, let the loop run
    empty = []
    r = eval_signal_check(empty)
    assert r.ok is True, r
    print(f"  empty         scores={empty}  ->  {show(r)}")

    print()
    print("All scenarios behaved correctly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
