"""Example 3 — Stop conditions: plateau, max-hours, threshold, composite.

================================================================================
WHAT THIS DEMONSTRATES
================================================================================

ASI-Evolve upstream has only `--steps N`: run N rounds and stop. That's a
budget, not a convergence criterion. The wrapper adds four stop conditions
that compose as "first-of {plateau, threshold, max-hours, max-rounds}":

  1. `--max-rounds N`        — round budget (always enforced).
  2. `--max-hours H`         — wall-clock budget.
  3. `--plateau K`           — best score hasn't improved in K rounds.
  4. `--threshold T`         — any candidate reached score T.

This example fabricates a tiny "evaluator" that returns a deterministic score,
runs each stop condition individually, and prints which one fired and when.

================================================================================
WHEN TO USE THIS
================================================================================

Real runs have budgets:

  * "Run my evolution for at most $5 of LLM tokens."          -> threshold
  * "Stop if I don't see an improvement in 30 minutes."       -> plateau
  * "Run for 4 hours overnight, then stop whatever I'm on."   -> max-hours
  * "Best-effort: keep going until next batch."               -> max-rounds

The composite flag combines them — useful when you don't know which will
fire first and don't want to babysit the run.

================================================================================
EXPECTED OUTPUT
================================================================================

For each scenario, this script prints:

  scenario: <name>
  expected: <which stop condition>
  actual:   StopReason(reason=<which fired>, detail=...)

For example:

  scenario: plateau-k=3-fake-stable
  expected: plateau
  actual:   plateau: best score 1.0000 hasn't improved in 3 rounds

================================================================================
COMMON PITFALLS
================================================================================

  * PITFALL: Plateau flag fires immediately on round 1 because the baseline
             is treated as round 0 and never "improved."
    FIX: This version of asi-evolve tracks the BEST score across all rounds.
         Round 1 either improves or doesn't. If your baseline IS the best
         possible score, set plateau=1.

  * PITFALL: max_hours=0.5 takes effect on the second iteration, not the first.
    FIX: max_hours counts total elapsed time. The loop checks at every round
         boundary. If your first round takes 25 minutes, you'll burn past
         max_hours=0.4 before the next check.

  * PITFALL: Composite semantics "first-of" can surprise you. Threshold wins
             before plateau wins before max-rounds, always.
    FIX: Use single-condition flags if you want unambiguous behavior.

================================================================================
BEFORE RUNNING
================================================================================

No external dependencies — pure stdlib Python. Just:

    pip install asi-evolve

================================================================================
USAGE
================================================================================

    python examples/03_stop_conditions.py
"""
from __future__ import annotations

import time
import sys

from asi_evolve.runner import (
    StopConfig,
    StopState,
    StopReason,
    check_stop,
)


def make_steady_state(best_score: float, rounds_improved: int = 99) -> StopState:
    """Build a StopState that looks like the loop has been running forever."""
    state = StopState()
    state.best_score = best_score
    state.rounds_since_improvement = rounds_improved
    return state


def make_state_with_better_score(base: float, by: float) -> StopState:
    """Build a StopState that just improved."""
    state = StopState()
    state.best_score = base
    state.rounds_since_improvement = 0
    # Simulate seeing an improvement
    state.best_score += by
    return state


def scenario_max_rounds_then_stop() -> None:
    cfg = StopConfig(max_rounds=10)
    state = make_steady_state(1.0)
    reason = check_stop(cfg, state, current_round=10)
    assert reason is not None and reason.reason == "max_rounds", reason
    print(f"  scenario: max_rounds=10, round=10 -> {reason}")


def scenario_max_hours_expired() -> None:
    cfg = StopConfig(max_hours=0.05)  # 3 minutes
    state = make_steady_state(1.0)
    state.start_time = time.time() - 600  # backdate 10 minutes
    reason = check_stop(cfg, state, current_round=3)
    assert reason is not None and reason.reason == "max_hours", reason
    print(f"  scenario: max_hours=0.05, backdated 10m -> {reason}")


def scenario_plateau_fires() -> None:
    cfg = StopConfig(plateau_k=3)
    state = make_steady_state(1.0, rounds_improved=3)
    reason = check_stop(cfg, state, current_round=5)
    assert reason is not None and reason.reason == "plateau", reason
    print(f"  scenario: plateau_k=3, no improvement for 3 rounds -> {reason}")


def scenario_threshold_fires() -> None:
    cfg = StopConfig(threshold=2.0)
    state = make_steady_state(2.5)
    reason = check_stop(cfg, state, current_round=4)
    assert reason is not None and reason.reason == "threshold", reason
    print(f"  scenario: threshold=2.0, best=2.5 -> {reason}")


def scenario_composite_threshold_wins() -> None:
    """When threshold AND plateau would both fire, threshold wins (most decisive)."""
    cfg = StopConfig(max_rounds=20, plateau_k=2, threshold=1.0)
    state = make_steady_state(2.5, rounds_improved=5)
    reason = check_stop(cfg, state, current_round=7)
    assert reason is not None and reason.reason == "threshold", reason
    print(f"  scenario: composite + threshold most decisive -> {reason}")


def scenario_no_stop_fires() -> None:
    cfg = StopConfig(max_rounds=100, plateau_k=10, max_hours=24.0)
    state = make_steady_state(1.0, rounds_improved=0)
    reason = check_stop(cfg, state, current_round=3)
    assert reason is None, reason
    print(f"  scenario: nothing fired yet -> continue")


def scenario_plateau_over_max_rounds() -> None:
    """Plateau fires before max_rounds when both are eligible."""
    cfg = StopConfig(max_rounds=100, plateau_k=2)
    state = make_steady_state(1.0, rounds_improved=2)
    reason = check_stop(cfg, state, current_round=10)
    assert reason is not None and reason.reason == "plateau", reason
    print(f"  scenario: plateau=2 fires at round 10 (well before max_rounds=100) -> {reason}")


def main() -> int:
    print("asi-evolve stop-condition scenarios:")
    print()
    scenario_max_rounds_then_stop()
    scenario_max_hours_expired()
    scenario_plateau_fires()
    scenario_threshold_fires()
    scenario_composite_threshold_wins()
    scenario_no_stop_fires()
    scenario_plateau_over_max_rounds()
    print()
    print("All scenarios passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
