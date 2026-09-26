"""asi-evolve CLI entry point.

Usage:
    asi-run [options]

The CLI is the canonical interface. Pass `--serve` to also boot the Flask
dashboard for live monitoring. Most flags map directly to RunOptions fields.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import asi_evolve


def _build_parser() -> argparse.ArgumentParser:
    """Build the asi-run argument parser. Factored out so tests can
    exercise flag parsing without invoking main() end-to-end."""
    parser = argparse.ArgumentParser(
        prog="asi-run",
        description=(
            "asi-evolve — run the ASI_Evolve autonomous evolutionary-search loop. "
            "Give it a problem, an initial candidate, and an evaluator script; "
            "asi-evolve will iterate until it finds a better solution."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  asi-run --problem ./problem.md --initial ./baseline.py \\
          --evaluator ./eval.py --max-rounds 50

  asi-run --serve --port 5000 --problem ./problem.md \\
          --initial ./baseline.py --evaluator ./eval.py

Watch the dashboard at http://127.0.0.1:5000 once the run starts.
""",
    )

    # --- Version (works without required args) ---
    parser.add_argument(
        "--version", "-V",
        action="version",
        version=f"asi-evolve {asi_evolve.__version__}",
    )

    # --- Required: problem + initial + evaluator ---
    parser.add_argument(
        "--problem", "-p",
        type=Path, required=True,
        help="Path to a markdown/text file describing the problem.",
    )
    parser.add_argument(
        "--initial", "-i",
        type=Path, required=True,
        help="Path to the initial candidate code (baseline to evolve from).",
    )
    parser.add_argument(
        "--evaluator", "-e",
        type=Path, required=True,
        help="Path to a Python file containing the evaluator function.",
    )
    parser.add_argument(
        "--eval-script",
        type=Path, default=None,
        help="Path to a shell wrapper around the evaluator. Defaults to '<evaluator>.sh'.",
    )
    parser.add_argument(
        "--cognition", "-c",
        type=Path, default=None,
        help="Optional: a paper.md, paper.pdf (auto-converted), or init_cognition.py.",
    )
    parser.add_argument(
        "--cognition-auto-add",
        action="store_true",
        help=(
            "Auto-seed each round's Analyzer summary into the cognition store "
            "for future FAISS retrieval. Most useful with --serve so the "
            "dashboard's cognition panel grows in real time. Off by default "
            "because headless runs accumulate cruft otherwise."
        ),
    )

    # --- Output ---
    parser.add_argument(
        "--name", "-n",
        type=str, default=None,
        help="Experiment name. Defaults to a timestamped slug.",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path, default=None,
        help="Output directory for runs/. Defaults to runs/<name>-<ts>/.",
    )

    # --- Provider ---
    parser.add_argument(
        "--provider",
        type=str, default="minimax",
        choices=["openai", "anthropic", "minimax", "google", "openrouter",
                 "xai", "deepseek", "mistral", "together", "groq", "fireworks",
                 "ollama", "lmstudio", "llamacpp", "vllm",
                 "koboldcpp", "textgen", "local", "openai-compat"],
        help="LLM provider. Default: minimax. Local options: ollama, lmstudio, "
             "llamacpp, vllm, koboldcpp, textgen — auto-detected from "
             "--base-url or pick explicitly.",
    )
    parser.add_argument(
        "--base-url",
        type=str, default="https://api.minimax.io/v1",
        help="API base URL. Default: https://api.minimax.io/v1 (MiniMax).",
    )
    parser.add_argument(
        "--api-key", "-k",
        type=str, default=None,
        help="API key. Defaults to the <PROVIDER>_API_KEY env var (e.g. "
             "MINIMAX_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY).",
    )
    parser.add_argument(
        "--model", "-m",
        type=str, default=None,
        help="Model name. Defaults to the per-provider canonical model.",
    )
    parser.add_argument(
        "--temperature", "-T",
        type=float, default=0.3,
        help="Sampling temperature. Default 0.3 — breaks determinism for "
             "small local models that get stuck in local minima. Use 0.0 for "
             "fully reproducible MiniMax runs.",
    )
    parser.add_argument(
        "--top-p",
        type=float, default=0.8,
        help="Top-p sampling. Default 0.8.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int, default=32768,
        help="Max tokens per response. Default 32768 (covers thinking+answer).",
    )
    parser.add_argument(
        "--request-timeout",
        type=int, default=120,
        help="Per-call read timeout (seconds). Default 120. Lower for "
             "fast-fail when the API hangs; raise (e.g. 240) for "
             "provider paths where long-thinking calls genuinely take "
             "120-180s.",
    )

    # --- MiniMax thinking effort ---
    parser.add_argument(
        "--thinking-effort",
        type=str, default=None, choices=["low", "high"],
        help="Thinking effort for MiniMax-M3 (low=cheap, high=careful).",
    )
    parser.add_argument(
        "--thinking-effort-low",
        action="store_true",
        help="Shortcut: --thinking-effort low.",
    )
    parser.add_argument(
        "--thinking-effort-high",
        action="store_true",
        help="Shortcut: --thinking-effort high.",
    )

    # --- Loop ---
    parser.add_argument(
        "--max-rounds",
        type=int, default=50,
        help="Maximum evolution rounds. Default 50.",
    )
    parser.add_argument(
        "--sample-n",
        type=int, default=3,
        help="Number of nodes sampled per round. Default 3.",
    )
    parser.add_argument(
        "--researcher-mode",
        choices=["diff", "full"],
        default="diff",
        help=(
            "How the Researcher proposes new candidates. "
            "'diff' (default): emit SEARCH/REPLACE blocks applied to the parent code. "
            "'full': rewrite the whole candidate from scratch. Use 'full' for small "
            "local models (qwen2.5-coder:7b, llama-3.1-8b) that often fail to "
            "produce matching diff search text."
        ),
    )
    parser.add_argument(
        "--max-hours",
        type=float, default=None,
        help="Wall-clock budget in hours. Stops when exceeded.",
    )
    parser.add_argument(
        "--plateau",
        type=int, default=None,
        help="Stop after K rounds without a new best score.",
    )
    parser.add_argument(
        "--threshold",
        type=float, default=None,
        help="Stop when any candidate reaches this score.",
    )

    # --- Resilience knobs (v0.1.4) ---
    parser.add_argument(
        "--inter-call-delay",
        type=float, default=0.0,
        help="Seconds to sleep AFTER each successful LLM call. Useful when "
             "the provider enforces a per-minute quota. Default 0 (no delay).",
    )
    parser.add_argument(
        "--max-consecutive-connection-failures",
        type=int, default=3,
        help="Stop the run after this many consecutive APIConnectionError "
             "steps (avoids burning hours on dead network). Default 3.",
    )

    # --- Surface ---
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Boot the Flask dashboard in parallel with the run.",
    )
    parser.add_argument(
        "--serve-only",
        action="store_true",
        help=(
            "Boot the dashboard pointed at an existing run directory "
            "(via --output/<name>/experiments/<name>/) WITHOUT running "
            "the loop. Use this to reconnect to a previously-completed "
            "run whose stats have been persisted to run_stats.json."
        ),
    )
    parser.add_argument(
        "--port",
        type=int, default=5000,
        help="Port for --serve. Default 5000.",
    )
    parser.add_argument(
        "--host",
        type=str, default="127.0.0.1",
        help="Host for --serve. Default 127.0.0.1.",
    )

    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    # Resolve API key from env if not passed
    if args.api_key is None:
        env_var_map = {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "minimax": "MINIMAX_API_KEY",
            "google": "GOOGLE_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
            "xai": "XAI_API_KEY",
            "deepseek": "DEEPSEEK_API_KEY",
            "mistral": "MISTRAL_API_KEY",
            "together": "TOGETHER_API_KEY",
            "groq": "GROQ_API_KEY",
            "fireworks": "FIREWORKS_API_KEY",
            # Local-model servers don't require real API keys, but the
            # OpenAI SDK still wants a non-empty string. We fall back to
            # "EMPTY" if no env var is set.
            "ollama": "OLLAMA_API_KEY",
            "lmstudio": "LMSTUDIO_API_KEY",
            "llamacpp": "LLAMACPP_API_KEY",
            "vllm": "VLLM_API_KEY",
            "koboldcpp": "KOBOLDCPP_API_KEY",
            "textgen": "TEXTGEN_API_KEY",
            "local": "LOCAL_API_KEY",
            "openai-compat": "OPENAI_API_KEY",
        }
        env_var = env_var_map.get(args.provider, "OPENAI_API_KEY")
        args.api_key = os.environ.get(env_var, "")
        if not args.api_key:
            # Local servers accept "EMPTY" or any placeholder — the SDK
            # still sends the Authorization header but the server ignores it.
            local_providers = {
                "ollama", "lmstudio", "llamacpp", "vllm",
                "koboldcpp", "textgen", "local",
            }
            if args.provider in local_providers:
                args.api_key = "EMPTY"
            else:
                print(
                    f"asi-evolve: no API key. Set ${env_var} or pass --api-key.",
                    file=sys.stderr,
                )
                return 2

    # Resolve model from per-provider default if not passed
    if args.model is None:
        from asi_evolve.providers import detect_provider, provider_config
        family = detect_provider(args.base_url)
        pc = provider_config(family, args.base_url)
        args.model = pc.default_model

    # Thinking effort shortcuts
    if args.thinking_effort_low:
        args.thinking_effort = "low"
    elif args.thinking_effort_high:
        args.thinking_effort = "high"

    # Per-agent thinking config (researcher=high, manager=high, engineer=low, analyzer=low)
    per_agent = None
    if args.thinking_effort is None and args.provider == "minimax":
        # Default MiniMax config: high on researcher + manager, low elsewhere
        per_agent = {
            "researcher": "high",
            "manager": "high",
            "engineer": "low",
            "analyzer": "low",
        }

    # Warn if the user explicitly set --thinking-effort on a non-MiniMax provider.
    # MiniMax-M3's reasoning_effort / thinking.budget_tokens params are silently
    # accepted by other providers (we verified via probe) but have NO EFFECT on
    # most of them (OpenAI, Anthropic, Google, etc.). Only Anthropic actually
    # honors thinking.budget_tokens as documented.
    if args.thinking_effort is not None:
        from asi_evolve.providers import _DEFAULTS, provider_config
        try:
            pc = provider_config(args.provider, args.base_url)
        except Exception:
            pc = None
        if args.provider != "minimax" and pc and not pc.supports_thinking:
            print(
                f"[asi-evolve] NOTE: --thinking-effort={args.thinking_effort} has no "
                f"effect on provider={args.provider}; this flag only does something on "
                f"MiniMax-M3 and Anthropic. Drop the flag on other providers to silence this message.",
                file=sys.stderr, flush=True,
            )

    # Name fallback
    if args.name is None:
        import time
        args.name = f"asi-evolve-{time.strftime('%Y%m%d-%H%M%S')}"

    # Validate required files exist (fail-fast, the kronos-finance way).
    # On Windows + Git Bash, stderr can get eaten by shell quirks, so we
    # also write the error to stdout + flush both streams to make it
    # impossible to miss.
    def _fail(reason: str) -> int:
        msg = f"\n[asi-evolve] FATAL: {reason}\n"
        sys.stderr.write(msg)
        sys.stderr.flush()
        sys.stdout.write(msg)
        sys.stdout.flush()
        # argparse-style usage so the user knows what was wrong
        parser.print_usage(sys.stderr)
        sys.stderr.flush()
        return 2

    for path in (args.problem, args.initial, args.evaluator):
        if not path.exists():
            return _fail(f"input file not found: {path}")
    if args.cognition is not None and not args.cognition.exists():
        return _fail(f"--cognition file not found: {args.cognition}")

    # Build RunOptions
    from asi_evolve.runner import Runner, RunOptions, StopReason

    options = RunOptions(
        name=args.name,
        problem=args.problem,
        initial_program=args.initial,
        evaluator=args.evaluator,
        eval_script=args.eval_script,
        cognition=args.cognition,
        cognition_auto_add=args.cognition_auto_add,
        provider=args.provider,
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        thinking_effort=args.thinking_effort,
        per_agent_thinking=per_agent,
        max_rounds=args.max_rounds,
        sample_n=args.sample_n,
        researcher_mode=args.researcher_mode,
        max_hours=args.max_hours,
        plateau_k=args.plateau,
        threshold=args.threshold,
        output_dir=args.output,
        inter_call_delay_seconds=args.inter_call_delay,
        max_consecutive_connection_failures=args.max_consecutive_connection_failures,
        request_timeout=args.request_timeout,
    )

    runner = Runner(options)

    # If --serve-only, skip the run loop entirely. Just boot the dashboard
    # pointed at the existing run directory so the user can view persisted
    # stats from a previous run.
    if args.serve_only:
        try:
            from asi_evolve.serve import start_dashboard_thread
            dashboard_thread = start_dashboard_thread(
                runner=runner,
                host=args.host,
                port=args.port,
                run_dir=options.output_dir or Path("runs"),
            )
            print(f"[serve-only] dashboard at http://{args.host}:{args.port}", file=sys.stderr)
            print(
                f"[serve-only] pointing at {options.output_dir}",
                file=sys.stderr,
            )
        except ImportError as e:
            print(f"asi-evolve: --serve-only requires flask (pip install asi-evolve[serve])", file=sys.stderr)
            return 1
        # Block on stdin like --serve does at the end
        try:
            import sys as _sys
            _sys.stdout.write("Press Enter to quit, or Ctrl-C to terminate immediately.\n")
            _sys.stdout.flush()
            _sys.stdin.readline()
        except (KeyboardInterrupt, EOFError):
            print("\n[serve-only] dashboard shutting down", file=sys.stderr)
        return 0

    # If --serve, boot the Flask dashboard in a background thread
    dashboard_thread = None
    if args.serve:
        try:
            from asi_evolve.serve import start_dashboard_thread
            dashboard_thread = start_dashboard_thread(
                runner=runner,
                host=args.host,
                port=args.port,
                run_dir=options.output_dir or Path("runs"),
            )
            print(f"[serve] dashboard at http://{args.host}:{args.port}", file=sys.stderr)
        except ImportError as e:
            print(f"asi-evolve: --serve requires flask (pip install asi-evolve[serve])", file=sys.stderr)
            return 1

    # Run the loop
    print(f"[asi-evolve] starting run '{args.name}'", file=sys.stderr)
    print(f"[asi-evolve] provider={args.provider} model={args.model}", file=sys.stderr)
    print(f"[asi-evolve] problem={args.problem}", file=sys.stderr)
    print(f"[asi-evolve] output={options.output_dir}", file=sys.stderr)

    try:
        # run_with_interrupt() handles Ctrl-C via a daemon worker thread +
        # main-thread SIGINT polling. On Windows + Git Bash this is the
        # only reliable way to interrupt a blocked C-level syscall
        # (httpx socket read). First Ctrl-C requests clean stop; second
        # Ctrl-C calls os._exit(130) which kills the process immediately.
        reason: StopReason = runner.run_with_interrupt()
    except KeyboardInterrupt:
        print("\n[asi-evolve] interrupted by user", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"\n[asi-evolve] fatal: {e}", file=sys.stderr)
        return 1

    print(f"\n[asi-evolve] stopped: {reason}", file=sys.stderr)

    # With --serve, the user came for the dashboard. Once the run completes
    # we keep the process alive so the user can keep inspecting results,
    # click links, copy code from the history table, etc. The dashboard's
    # status endpoint already shows `round: complete` once the run finishes,
    # so the user knows it's done.
    #
    # Without --serve, we exit normally — headless runs should NOT block
    # the terminal waiting for a keypress.
    if args.serve and dashboard_thread is not None:
        print(
            f"[serve] run complete. Dashboard remains live at http://{args.host}:{args.port}",
            file=sys.stderr,
        )
        print(
            "[serve] Press Enter to quit, or Ctrl-C to terminate immediately.",
            file=sys.stderr,
        )
        try:
            # Block on stdin so the user controls shutdown. The dashboard
            # thread is daemon=True so it dies with the process.
            import sys as _sys
            _sys.stdout.write("> ")
            _sys.stdout.flush()
            _sys.stdin.readline()
        except (KeyboardInterrupt, EOFError):
            print("\n[serve] dashboard shutting down", file=sys.stderr)
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
