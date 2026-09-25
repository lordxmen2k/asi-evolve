#!/usr/bin/env python3
"""Probe the MiniMax-M3 endpoint to characterize connection-failure modes.

Run with a valid API key:

    MINIMAX_API_KEY=sk-cp-... python tests/manual/probe_minimax.py

What this verifies:
1. Plain connectivity — can we reach api.minimax.io at all?
2. Auth round-trip — does our key work?
3. Latency distribution — what's a normal round-trip vs. a hung socket?
4. Reasoning-effort param acceptance — the wrapper passes
   reasoning_effort={"effort":"high"} to MiniMax. Does that work?
5. Streaming vs non-streaming — does either hang?
6. Long prompt (large input_tokens) — does token-count-bloat correlate
   with hang?

Output: prints per-test result + writes JSON to probe_minimax.json.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Optional

import httpx


def main() -> None:
    api_key = os.environ.get("MINIMAX_API_KEY")
    if not api_key:
        print("ERROR: set MINIMAX_API_KEY env var first.", file=sys.stderr)
        sys.exit(2)

    base_url = os.environ.get("MINIMAX_BASE_URL", "https://api.minimax.io/v1")
    out: dict = {"base_url": base_url, "results": []}

    # 1. Connectivity — minimal POST
    res = _time(call_fn=lambda c: c.post(
        "/chat/completions",
        json={"model": "MiniMax-M3", "messages": [{"role": "user", "content": "hi"}],
              "max_tokens": 2},
    ))
    out["results"].append({"name": "minimal-completion", **res})
    print_result("minimal-completion", res)

    # 2. Latency baseline — 5 short calls
    lats = []
    for i in range(5):
        r = _time(call_fn=lambda c: c.post(
            "/chat/completions",
            json={"model": "MiniMax-M3", "messages": [{"role": "user", "content": "hi"}],
                  "max_tokens": 2},
        ))
        lats.append(r["elapsed_s"])
    out["latency_min_s"] = min(lats)
    out["latency_max_s"] = max(lats)
    out["latency_median_s"] = statistics.median(lats)
    print(f"latency (5 trials): min={min(lats):.3f}s "
          f"median={statistics.median(lats):.3f}s max={max(lats):.3f}s")

    # 3. Reasoning-effort param shape
    for params in (
        {"reasoning_effort": "high"},
        {"thinking_effort": "high"},
        {"reasoning": {"effort": "high"}},
        {"thinking": {"type": "enabled", "budget_tokens": 2048}},
        {"enable_thinking": True},
    ):
        res = _time(call_fn=lambda c: c.post(
            "/chat/completions",
            json={"model": "MiniMax-M3", "messages": [{"role": "user", "content": "hi"}],
                  "max_tokens": 2, **params},
        ))
        out["results"].append({"name": f"param-{list(params.keys())[0]}", **res})
        print_result(f"param-{list(params.keys())[0]}", res)

    # 4. Long call — needs a prompt + budget that actually exercise
    # the long-thinking path (60-180s). Simple prompts ("What is 2+2?")
    # are answered in 1-2s even with reasoning_effort=high because the
    # model has nothing to reason about. Use an open-ended prompt +
    # large max_tokens + reasoning_effort=high.
    print("\nrunning long-thinking call (this may take 30-180s)...")
    long_prompt_text = (
        "You are debugging a performance regression in a distributed GPU scheduler.\n"
        "The throughput dropped 30% after a code change that added priority-aware batching.\n"
        "Walk through 5 distinct hypotheses, one by one. For each hypothesis:\n"
        "  - explain the failure mode with concrete numbers\n"
        "  - describe how to verify it (commands, metrics, logs)\n"
        "  - state a confidence (low/medium/high) and what would change your mind\n"
        "Be specific — no hedging."
    )
    res = _time(call_fn=lambda c: c.post(
        "/chat/completions",
        json={"model": "MiniMax-M3",
              "messages": [{"role": "user", "content": long_prompt_text}],
              "max_tokens": 8000, "reasoning_effort": "high"},
    ), timeout=600.0)
    out["results"].append({"name": "long-thinking", **res})
    print_result("long-thinking", res)

    # 5. Long prompt (large input_tokens) — 4000-token prompt
    long_prompt = "x" * 16000  # ~4000 tokens
    res = _time(call_fn=lambda c: c.post(
        "/chat/completions",
        json={"model": "MiniMax-M3",
              "messages": [{"role": "user", "content": f"Summarize: {long_prompt}"}],
              "max_tokens": 50},
    ), timeout=60.0)
    out["results"].append({"name": "long-prompt", **res})
    print_result("long-prompt", res)

    # Write results. force UTF-8 because Windows default is cp1252 and
    # the response body can include emoji / Chinese characters.
    out_path = Path("probe_minimax.json")
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResults written to {out_path}")


def _time(call_fn, timeout: float = 30.0) -> dict:
    """Run call_fn(client) under httpx.Client and capture status/elapsed/error."""
    api_key = os.environ.get("MINIMAX_API_KEY")
    base_url = os.environ.get("MINIMAX_BASE_URL", "https://api.minimax.io/v1")
    client = httpx.Client(
        base_url=base_url,
        headers={"Authorization": f"Bearer {api_key}",
                 "Content-Type": "application/json"},
        timeout=timeout,
    )
    t0 = time.time()
    try:
        r = call_fn(client)
        elapsed = time.time() - t0
        body = r.text[:500]
        return {"status": r.status_code, "elapsed_s": elapsed,
                "ok": r.status_code < 400, "body_preview": body}
    except Exception as e:
        elapsed = time.time() - t0
        return {"error": f"{type(e).__name__}: {e}", "elapsed_s": elapsed, "ok": False}
    finally:
        client.close()


def print_result(name: str, res: dict) -> None:
    if res.get("ok"):
        print(f"  {name}: OK status={res['status']} elapsed={res['elapsed_s']:.3f}s")
    elif res.get("error"):
        print(f"  {name}: ERROR {res['error']} (elapsed {res['elapsed_s']:.3f}s)")
    else:
        print(f"  {name}: status={res.get('status')} elapsed={res.get('elapsed_s', 0):.3f}s")


if __name__ == "__main__":
    main()

# Run summary
