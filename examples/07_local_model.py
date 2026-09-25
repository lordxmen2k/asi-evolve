"""Example 7 — Run asi-evolve against a local model (Ollama, LM Studio, llama.cpp, vLLM).

================================================================================
WHAT THIS DEMONSTRATES
================================================================================

How to point asi-evolve at a local LLM server instead of a cloud API.
asi-evolve v0.1.4 auto-detects 6 popular local servers by URL/port:

  * **Ollama** — http://localhost:11434/v1
  * **LM Studio** — http://localhost:1234/v1
  * **llama.cpp server** — http://localhost:8080
  * **vLLM** — http://localhost:8000/v1
  * **KoboldCpp** — http://localhost:5001/v1
  * **text-generation-webui (oobabooga)** — http://localhost:7860

Plus a generic `local` catch-all for any other localhost URL.

Local servers don't need real API keys — the wrapper falls back to "EMPTY"
when no env var is set, which the OpenAI SDK accepts (the server ignores
the bogus token).

================================================================================
WHEN TO USE THIS
================================================================================

* You have an RTX 4090 / 4070 SUPER / Apple M-series and want to iterate
  without API costs.
* The problem requires a 32B+ code-writing model (Ollama's `qwen2.5-coder:32b`,
  `deepseek-coder-v2:16b`, or `codellama:34b`) that beats MiniMax-M3 on
  this domain.
* You're prototyping offline (air-gapped environment, no internet).
* You're using an enterprise Ollama endpoint (e.g. http://gpu-server.lan:11434/v1).

================================================================================
EXPECTED OUTPUT
================================================================================

Each local server returns an OpenAI-compatible response, so the run looks
identical to a cloud run in terms of log output. The difference is speed:
a 70B model on a 4090 takes 5-15s per Researcher call instead of 30-90s
on MiniMax-M3. The trade-off: zero API cost, but you need the hardware.

================================================================================
COMMON PITFALLS
================================================================================

  * PITFALL: Forgetting to start the server. Ollama needs `ollama serve`,
    LM Studio needs the server toggled in the GUI, llama.cpp needs
    `./server -m model.gguf --port 8080`. Without the server, you get
    `httpx.ConnectError: All connection attempts failed`.

  * PITFALL: Using a chat-tuned model for code-writing. `llama3.1:8b-chat`
    is fine for the Researcher/Analyzer, but for code generation prefer
    `qwen2.5-coder:32b`, `deepseek-coder-v2:16b`, or `codellama:34b`.

  * PITFALL: Setting `--max-tokens` too low. Local models vary widely in
    context length. Ollama defaults to 4096 — bump it to 8192 or higher
    for long Researcher prompts.

  * PITFALL: Not setting `--thinking-effort low` on MiniMax-style thinking
    modes. Some Ollama models emit `<|think|>` blocks that confuse the
    JSON parser. Use `--thinking-effort low` or pick a model that
    doesn't emit thinking tokens.

  * PITFALL: Hitting `--max-consecutive-connection-failures` when the
    model is slow. Local inference on a 70B model can take 30-60s per
    call. The wrapper's default 3 retries × 5s backoff = 15s may not
    be enough. Bump `--max-consecutive-connection-failures` to 5+ when
    running locally.

================================================================================
USAGE (per local server)
================================================================================
"""

# ---- Ollama -----------------------------------------------------------------
# 1. Pull a model:   `ollama pull qwen2.5-coder:32b`
# 2. Start server:   `ollama serve`  (default port 11434)
# 3. Run:
#    asi-run \\
#      --problem problem.md --initial initial.py --evaluator eval.py \\
#      --eval-script eval.sh --cognition cognition.md \\
#      --name my_run \\
#      --provider ollama \\
#      --base-url http://localhost:11434/v1 \\
#      --model qwen2.5-coder:32b \\
#      --max-rounds 8 --max-consecutive-connection-failures 5 \\
#      --output runs/my_run

# ---- LM Studio --------------------------------------------------------------
# 1. Open LM Studio, download a model, start the local server (port 1234)
# 2. Run:
#    asi-run \\
#      --problem problem.md --initial initial.py --evaluator eval.py \\
#      --eval-script eval.sh --cognition cognition.md \\
#      --name my_run \\
#      --provider lmstudio \\
#      --base-url http://localhost:1234/v1 \\
#      --model ""  # LM Studio uses whatever model is loaded in the GUI
#      --output runs/my_run

# ---- llama.cpp server -------------------------------------------------------
# 1. Build server:   `make server` in llama.cpp/
# 2. Start:          `./server -m model.gguf --port 8080`
# 3. Run:
#    asi-run \\
#      --problem problem.md --initial initial.py --evaluator eval.py \\
#      --eval-script eval.sh --cognition cognition.md \\
#      --name my_run \\
#      --provider llamacpp \\
#      --base-url http://localhost:8080 \\
#      --model ""  # or whatever the loaded model's name is
#      --output runs/my_run

# ---- vLLM -------------------------------------------------------------------
# 1. Start:          `vllm serve meta-llama/Llama-3.1-70B-Instruct --port 8000`
# 2. Run:
#    asi-run \\
#      --problem problem.md --initial initial.py --evaluator eval.py \\
#      --eval-script eval.sh --cognition cognition.md \\
#      --name my_run \\
#      --provider vllm \\
#      --base-url http://localhost:8000/v1 \\
#      --model meta-llama/Llama-3.1-70B-Instruct \\
#      --output runs/my_run

# ---- Python API (all providers) --------------------------------------------
from pathlib import Path
from asi_evolve.runner import Runner, RunOptions


def run_with_local_model(provider: str, base_url: str, model: str, name: str):
    """Generic helper that runs the tiny-ml sample against any local server."""
    opts = RunOptions(
        name=name,
        problem=Path("/workspace/asi-samples/02-tiny-ml-scheduler/problem.md"),
        initial_program=Path(
            "/workspace/asi-samples/02-tiny-ml-scheduler/initial_program"
        ),
        evaluator=Path("/workspace/asi-samples/02-tiny-ml-scheduler/evaluator.py"),
        eval_script=Path("/workspace/asi-samples/02-tiny-ml-scheduler/eval.sh"),
        cognition=Path("/workspace/asi-samples/02-tiny-ml-scheduler/cognition.md"),
        provider=provider,
        base_url=base_url,
        model=model,
        # Local models are slower → bump the connection-failure tolerance.
        # Default is 3 (≈27 min of dead retries on cloud); 5 is more lenient.
        max_consecutive_connection_failures=5,
        # Skip inter-call delay for local (no per-minute quota).
        inter_call_delay_seconds=0.0,
        # Keep the budget tight — local hardware is the constraint.
        max_rounds=8,
        plateau_k=3,
        max_hours=4.0,
        output_dir=Path(f"runs/{name}"),
    )
    runner = Runner(opts)
    return runner.run()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description="Run a local-model asi-evolve experiment"
    )
    p.add_argument(
        "--provider",
        choices=["ollama", "lmstudio", "llamacpp", "vllm", "koboldcpp",
                 "textgen", "local"],
        default="ollama",
    )
    p.add_argument(
        "--base-url", default=None,
        help="Auto-detect from provider if not given "
             "(Ollama: 11434, LMStudio: 1234, llama.cpp: 8080, vLLM: 8000)",
    )
    p.add_argument("--model", default=None, help="Model name (provider-specific)")
    p.add_argument("--name", default="local_model_run", help="Run name")
    args = p.parse_args()

    # Auto-fill defaults if user didn't override
    if args.base_url is None:
        defaults = {
            "ollama": "http://localhost:11434/v1",
            "lmstudio": "http://localhost:1234/v1",
            "llamacpp": "http://localhost:8080",
            "vllm": "http://localhost:8000/v1",
            "koboldcpp": "http://localhost:5001/v1",
            "textgen": "http://localhost:7860",
            "local": "http://localhost:8000/v1",
        }
        args.base_url = defaults[args.provider]
    if args.model is None:
        model_defaults = {
            "ollama": "qwen2.5-coder:32b",
            "lmstudio": "local-model",
            "llamacpp": "gpt-3.5-turbo",
            "vllm": "meta-llama/Llama-3.1-8B-Instruct",
            "koboldcpp": "koboldcpp",
            "textgen": "text-generation-webui",
            "local": "local-model",
        }
        args.model = model_defaults[args.provider]

    print(f"[asi-evolve] provider={args.provider} base_url={args.base_url}")
    print(f"[asi-evolve] model={args.model}")
    stop_reason = run_with_local_model(args.provider, args.base_url, args.model, args.name)
    print(f"[asi-evolve] stopped: {stop_reason}")
