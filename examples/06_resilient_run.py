"""Example 6 — Resilient run: inter-call delay + connection-failure circuit breaker.

================================================================================
WHAT THIS DEMONSTRATES
================================================================================

When you point asi-evolve at a provider that's flaky or rate-limited
(MiniMax-M3 at peak hours, a local model server that OOMs, etc.), the default
retry policy can burn hours on dead network. v0.1.4 adds two user-configurable
knobs to stop that:

  * `--inter-call-delay SECONDS` — sleep N seconds AFTER each successful LLM
    call. Helps throttle yourself out of per-minute quotas. Default 0 (off).
  * `--max-consecutive-connection-failures N` — circuit-breaker. After N
    consecutive `APIConnectionError` steps, the run stops with a clean
    `StopReason("connection_failures", ...)` instead of spending another
    9-minute retry budget on the next step. Default 3.

This example shows the Python API (not the CLI). The same flags are wired
into both surfaces.

================================================================================
WHEN TO USE THIS
================================================================================

* You're on MiniMax-M3 and your run dies every hour with "Server disconnected".
* You're on a provider with a per-minute quota (DeepSeek, Mistral during
  business hours, local Ollama when other processes compete for GPU).
* You want to run an unattended experiment overnight and don't want it to
  burn 8 hours of electricity silently retrying.

The plateau counter also gets smarter in v0.1.4: a failed step now ticks the
plateau counter the same way a no-improvement step does. So `--plateau 3`
combined with a connection storm will stop the run after ~3 dead rounds
instead of running the full round budget.

================================================================================
EXPECTED OUTPUT
================================================================================

When the circuit breaker trips you'll see something like:

  [asi-evolve] circuit breaker tripped: 3 consecutive connection failures
  (threshold 3). Requesting stop. Last error: APIConnectionError: Connection
  error.
  [asi-evolve] Stop reason: connection_failures: 3 consecutive API connection
  failures

When inter-call-delay is active, you'll see ~N seconds of wall-clock time
between rounds that didn't have any other delay.

================================================================================
COMMON PITFALLS
================================================================================

  * PITFALL: Setting `--max-consecutive-connection-failures 1`. That's
    brittle — a single transient drop will abort the run. Default of 3 is
    enough to absorb typical MiniMax-M3 jitter.

  * PITFALL: Setting `--inter-call-delay` too high (e.g., 30s) on a fast
    provider. The total run time balloons: 50 rounds × 30s = 25 minutes
    of pure sleep. Use 1-3s for most providers.

  * PITFALL: Relying on `--max-consecutive-connection-failures` alone and
    forgetting `--plateau`. The circuit breaker only triggers on ALL
    consecutive failures — a single success resets the counter. If the
    provider is partially flaky (1 success, 1 fail, 1 success, 1 fail), the
    breaker never fires. `--plateau` is the more durable safety net.

================================================================================
FULL SOURCE
================================================================================
"""

from pathlib import Path
from asi_evolve.runner import Runner, RunOptions


def build_sample_paths() -> dict[str, Path]:
    """Resolve the tiny-ml scheduler sample files (sibling of this example)."""
    sample = Path(__file__).parent.parent / "samples" / "02-tiny-ml-scheduler"
    if not sample.exists():
        # Fallback: download-style fetch from the repo's samples dir
        sample = Path("~/asi-samples/02-tiny-ml-scheduler").expanduser()
    return {
        "problem": sample / "problem.md",
        "initial": sample / "initial_program",
        "evaluator": sample / "evaluator.py",
        "eval_script": sample / "eval.sh",
        "cognition": sample / "cognition.md",
    }


def main() -> None:
    paths = build_sample_paths()
    if not paths["problem"].exists():
        print(
            f"asi-evolve: sample not found at {paths['problem']}. "
            "Skipping; this example is meant for the user-facing CLI.",
            flush=True,
        )
        return

    options = RunOptions(
        name="resilient_tiny_ml",
        problem=paths["problem"],
        initial_program=paths["initial"],
        evaluator=paths["evaluator"],
        eval_script=paths["eval_script"],
        cognition=paths["cognition"],
        # v0.1.4 resilience knobs:
        inter_call_delay_seconds=2.0,           # throttle successful calls
        max_consecutive_connection_failures=2,  # abort after 2 dead retries
        # Standard stop conditions:
        plateau_k=5,
        max_hours=2.0,
        max_rounds=20,
        output_dir=Path("runs/resilient-tiny-ml"),
    )

    runner = Runner(options)
    stop_reason = runner.run()
    print(f"[asi-evolve] Stop reason: {stop_reason}")


if __name__ == "__main__":
    main()
