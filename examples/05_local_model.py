"""Example 5 — Run against a local model server (Ollama, LM Studio, llama.cpp, vLLM).

================================================================================
WHAT THIS DEMONSTRATES
================================================================================

asi-evolve auto-detects 6 popular local servers by URL/port. No API key
needed — the wrapper falls back to "EMPTY" automatically.

  * Ollama        → http://localhost:11434/v1
  * LM Studio     → http://localhost:1234/v1
  * llama.cpp     → http://localhost:8080
  * vLLM          → http://localhost:8000/v1
  * KoboldCpp     → http://localhost:5001/v1
  * text-gen-webui→ http://localhost:7860

For local models, ALWAYS pass:
  --researcher-mode full       (small models struggle with diff SEARCH/REPLACE)
  --temperature 0.3            (escapes local-minimum loops)
  --request-timeout 600        (cold-cache first call can be slow)
  --max-consecutive-connection-failures 5   (local servers hiccup)

================================================================================
USAGE
================================================================================

    # In one terminal:
    ollama pull qwen2.5-coder:7b
    ollama serve

    # In another:
    python examples/05_local_model.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from asi_evolve.runner import Runner, RunOptions


def main() -> int:
    import asi_evolve
    demo = Path(asi_evolve.__file__).parent / "_vendor" / "ASI_Evolve" / "experiments" / "circle_packing_demo"

    base_url = os.environ.get("ASI_LOCAL_BASE_URL", "http://localhost:11434/v1")
    model = os.environ.get("ASI_LOCAL_MODEL", "qwen2.5-coder:7b")

    # No api_key → wrapper falls back to "EMPTY"
    options = RunOptions(
        name="example-05-local",
        problem=demo / "input.md",
        initial_program=demo / "initial_program",
        evaluator=demo / "evaluator.py",
        eval_script=demo / "eval.sh",
        provider="ollama",                    # auto-detected from URL too
        base_url=base_url,
        api_key=os.environ.get("ASI_LOCAL_API_KEY", ""),  # usually empty
        model=model,
        max_rounds=2,
        researcher_mode="full",               # ← important for small models
        temperature=0.3,                      # ← breaks out of local-min loops
        request_timeout=600,                  # ← first call can be slow
        max_consecutive_connection_failures=5,
        output_dir=Path("./runs/example-05-local"),
    )

    reason = Runner(options).run()
    print(f"[example-05] {model} @ {base_url}: {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
