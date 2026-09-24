"""Example 2 — Real LLM infra problem: evolve an inference-scheduler policy.

================================================================================
WHAT THIS DEMONSTRATES
================================================================================

How to take a downstream problem from the upstream ASI-Evolve README walkthrough
and run it through our wrapper.

The upstream README at lines 85-200 describes a walkthrough where you're an ML
infra engineer trying to evolve a smarter request-scheduling policy for LLM
serving. The walkthrough is a HOW-TO, not a pre-built experiment folder, so we
construct the inputs here and run the loop.

The interesting parts:
  * The "evaluator" is real Python that simulates a serving queue with budget
    constraints and computes throughput + P99 latency.
  * The "initial program" is a naive continuous-batching scheduler.
  * The "cognition" input is a paper-style markdown with five rules of thumb
    for scheduler design. asi-evolve hands these to the Researcher as context.

================================================================================
WHEN TO USE THIS
================================================================================

This is the canonical pattern for "I have a real ML infra problem, want to
attack it with evolutionary search":

  1. Pick the heuristic you want to evolve (the "program").
  2. Write a deterministic evaluator that scores candidate -> a number.
  3. Provide a small curriculum in markdown (the "cognition") so the Researcher
     has the design context an experienced engineer would have.
  4. Let asi-evolve run for K rounds and inspect the leaderboard.

================================================================================
EXPECTED OUTPUT
================================================================================

After ~30-60 minutes on a real LLM:

  best_score: <throughput-in-req/sec>
  best_code:  <the evolved scheduler's body>
  lessons:    <3-5 short insights the Analyzer wrote, e.g. "P99 was the
              binding constraint; candidates that sharded tokens won">

================================================================================
COMMON PITFALLS
================================================================================

  * PITFALL: The eval script doesn't pin a deterministic seed.
    FIX: Set numpy / random seeds inside the evaluator. Without that the loop
         will reward candidates that happened to score high on a lucky run.

  * PITFALL: The evaluator times out at runtime (>5s per candidate).
    FIX: Make the eval cheaper. If a single eval is 30s, a 50-round loop takes
         25 minutes. If it's 5min, you're at 4 hours and the loop won't have
         time to find anything useful.

  * PITFALL: Curriculum is too verbose.
    FIX: 5-10 atomic insight statements work better than a 2000-word treatise.
         Use the optional `--curate-cognition` flag (see example 04) if you
         want us to compress it.

================================================================================
BEFORE RUNNING
================================================================================

    pip install asi-evolve

================================================================================
USAGE
================================================================================

From an asi-evolve checkout:

    export MINIMAX_API_KEY=sk-...
    python examples/02_inference_scheduler.py

Watch progress in the file ./runs/inference-scheduler-*/logs/evolve.log.
"""
from __future__ import annotations

import os
from pathlib import Path

from asi_evolve.runner import Runner, RunOptions


PROBLEM = """\
# Inference-Scheduler Evolution

## Goal
You are an ML infra engineer. The team uses a fixed continuous-batching
scheduler for LLM serving; you want to evolve a smarter scheduling policy
that maximizes throughput subject to P99 latency staying under 200ms.

## Constraints
* GPU memory budget: 24 GB
* P99 latency budget: 200 ms
* Sequence limit: 2048 tokens per request

## What you get
* The current scheduler: naive continuous batching (in `initial_program`).
* A benchmark harness (in `evaluator.py`) that runs a synthetic 200-request
  trace through your scheduler and returns (throughput, P99) in JSON.

## Target
A scheduler that beats the baseline (160 req/sec, P99 180 ms) by >=30%
throughput at P99 still <= 200 ms.
"""

INITIAL_PROGRAM = '''\
"""Naive continuous-batching scheduler for LLM serving."""

def schedule(queue: list, gpu_mem_free_gb: float) -> list:
    """Select which requests to batch in this iteration.

    Args:
        queue: list of dicts with keys {id, prompt_tokens, max_new_tokens,
              arrival_ms, priority}. The queue is sorted by arrival_ms.
        gpu_mem_free_gb: free GPU memory available for this batch.

    Returns:
        list of request ids to schedule in the current batch.
    """
    # Naive continuous-batching policy: take from the head of the queue until
    # we run out of memory.
    selected = []
    used = 0.0
    for req in queue:
        cost_gb = (req["prompt_tokens"] + req["max_new_tokens"]) / 1e6  # rough
        if used + cost_gb <= gpu_mem_free_gb * 0.85:
            selected.append(req["id"])
            used += cost_gb
    return selected


if __name__ == "__main__":
    import json, sys
    trace = json.load(sys.stdin)
    batches = 0
    for step in trace:
        picks = schedule(step["queue"], step["gpu_mem_free_gb"])
        batches += 1
    print(json.dumps({"selections": batches}))
'''

EVALUATOR = '''\
"""Evaluator for the inference-scheduler evolution.

Matches the upstream eval contract (see ASI-Evolve experiments/circle_packing_demo/
evaluator.py): the framework calls `python3 evaluator.py <code_file> <output_json>`
from a per-step cwd. The evaluator imports the candidate's `schedule(queue, gpu)`
function, runs it through a deterministic synthetic trace, and writes JSON.
"""

import json
import sys
import time
import random
import importlib.util
from pathlib import Path

TARGET_THROUGHPUT = 200  # req/sec
TARGET_P99_MS = 200


def load_candidate(code_path: str):
    """Load the candidate module from a file with no .py extension.

    The framework writes candidate code to `steps/step_N/code` (no extension),
    so `importlib.util.spec_from_file_location` returns a NoneType loader for
    such paths. We use SourceFileLoader explicitly.
    """
    from importlib.machinery import SourceFileLoader
    loader = SourceFileLoader("candidate", code_path)
    spec = importlib.util.spec_from_loader("candidate", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def synth_trace(n_requests: int = 200, n_steps: int = 12):
    """Generate a deterministic synthetic trace."""
    rng = random.Random(0)
    arrivals = list(range(0, n_steps * 50, 50))[:n_steps]
    queue = []
    for i in range(n_requests):
        arrival = arrivals[rng.randint(0, len(arrivals) - 1)]
        queue.append({
            "id": f"req-{i:03d}",
            "prompt_tokens": rng.choice([256, 384, 512, 768]),
            "max_new_tokens": rng.choice([128, 200, 256]),
            "arrival_ms": arrival,
            "priority": rng.randint(1, 3),
        })
    return queue


def run_one_step(scheduler, queue, gpu_mem_free_gb):
    """Simulate one iteration. Returns (n_scheduled, latency_ms)."""
    t0 = time.perf_counter()
    picks = scheduler.schedule(queue, gpu_mem_free_gb)
    latency_ms = (time.perf_counter() - t0) * 1000
    return len(picks), latency_ms


def evaluate(code_path: str) -> dict:
    candidate = load_candidate(code_path)

    queue = synth_trace()
    gpu_mem = 24.0

    latencies = []
    n_scheduled_total = 0
    n_steps = 12
    sim_seconds_per_step = 1.0  # each step ~= 1 second of real serving

    for _ in range(n_steps):
        n_sched, lat = run_one_step(candidate, queue, gpu_mem)
        latencies.append(lat)
        n_scheduled_total += n_sched

    throughput = n_scheduled_total / (n_steps * sim_seconds_per_step)
    p99_latency_ms = sorted(latencies)[int(0.99 * len(latencies)) - 1] if latencies else 999

    # Composite score: throughput subject to P99 budget
    if p99_latency_ms > TARGET_P99_MS:
        score = 0.0  # P99 over budget - invalidate this candidate
    else:
        score = throughput / TARGET_THROUGHPUT

    return {
        "success": True,
        "eval_score": score,
        "score": score,
        "throughput": throughput,
        "p99_latency_ms": p99_latency_ms,
        "n_scheduled": n_scheduled_total,
    }


if __name__ == "__main__":
    """Upstream contract: `python3 evaluator.py <code_file> <output_json>`."""
    if len(sys.argv) < 3:
        print("Usage: python evaluator.py <code_file> <output_json>", file=sys.stderr)
        sys.exit(1)
    code_path = sys.argv[1]
    output_file = sys.argv[2]
    result = evaluate(code_path)
    Path(output_file).write_text(json.dumps(result, indent=2))
'''

COGNITION = """\
# Domain heuristics for LLM serving schedulers

These are the design rules an experienced serving engineer would have in
head before touching the scheduler. The Researcher agent reads these between
rounds to inform its proposals.

1. **P99 latency is the binding constraint**, not average latency. A scheduler
   that improves mean throughput at the cost of tail latency loses the eval.

2. **Token budgets dominate memory.** A scheduler that ignores
   `max_new_tokens` on each request will overcommit GPU and stall.

3. **Continuous batching wins on prefill-dominated workloads** (long prompts,
   short outputs). For decode-dominated workloads, request priority matters
   more than arrival order.

4. **SLO-aware schedulers** (those that pre-compute whether the next request
   fits before accepting it) consistently beat naive "fill the batch"
   strategies. Plan first, schedule second.

5. **Preemption is cheap if you do it right.** Migrating an in-flight
   request's KV-cache to disk instead of recomputing saves 50-80% of
   preemption cost. Don't recompute.
"""

EVAL_SH = '''#!/usr/bin/env bash
# Run the candidate scheduler and emit results.json.
# Matches the upstream eval contract (see ASI-Evolve experiments/circle_packing_demo/eval.sh).
# The framework invokes `bash eval.sh` (no args) from a per-step cwd; we
# derive the code path from $PWD and the evaluator path from there.
set -e
set -o pipefail

STEP_DIR="$(pwd)"
# The step cwd is `steps/step_N`. The experiment dir is its grandparent.
EXPERIMENT_DIR="$(dirname "$(dirname "$STEP_DIR")")"
SRC_CODE_FILE="${STEP_DIR}/code"
RESULT_JSON="${STEP_DIR}/results.json"
EVALUATOR_PY="${EXPERIMENT_DIR}/evaluator.py"

if [ ! -f "$SRC_CODE_FILE" ]; then
    echo "ERROR: Source code file not found: ${SRC_CODE_FILE}" >&2
    exit 1
fi
if [ ! -f "$EVALUATOR_PY" ]; then
    echo "ERROR: Evaluator script not found: ${EVALUATOR_PY}" >&2
    exit 1
fi

python3 "$EVALUATOR_PY" "$SRC_CODE_FILE" "$RESULT_JSON"

# Print the score so the framework's log has it. The framework reads
# results.json for the eval_score field; stdout is just for humans.
if [ -f "$RESULT_JSON" ]; then
    SCORE=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('eval_score', 0.0))" "$RESULT_JSON")
    echo "  eval_score: $SCORE"
fi
exit 0
'''


def main() -> int:
    work_dir = Path("./work") / "inference_scheduler"
    work_dir.mkdir(parents=True, exist_ok=True)

    (work_dir / "input.md").write_text(PROBLEM)
    (work_dir / "initial_program").write_text(INITIAL_PROGRAM)
    (work_dir / "evaluator.py").write_text(EVALUATOR)
    (work_dir / "cognition.md").write_text(COGNITION)

    eval_sh = work_dir / "eval.sh"
    eval_sh.write_text(EVAL_SH)
    eval_sh.chmod(0o755)

    options = RunOptions(
        name="inference_scheduler",
        problem=work_dir / "input.md",
        initial_program=work_dir / "initial_program",
        evaluator=work_dir / "evaluator.py",
        cognition=work_dir / "cognition.md",
        eval_script=eval_sh,
        provider="minimax",
        base_url="https://api.minimax.io/v1",
        api_key=os.environ.get("MINIMAX_API_KEY", ""),
        model="MiniMax-M3",
        max_rounds=10,                # short for the example
        max_tokens=32768,
        thinking_effort="high",        # careful planning for the Researcher
        plateau_k=3,                  # stop after 3 rounds without improvement
        output_dir=Path("./runs") / "inference-scheduler-example",
    )

    if not options.api_key:
        print("asi-evolve: set MINIMAX_API_KEY before running.", flush=True)
        return 2

    runner = Runner(options)
    reason = runner.run()
    print()
    print(f"[asi-evolve] stopped: {reason}", flush=True)
    print(f"[asi-evolve] inspect runs at: {options.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
