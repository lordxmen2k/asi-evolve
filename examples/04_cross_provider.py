"""Example 4 — Same loop, four different LLM providers.

================================================================================
WHAT THIS DEMONSTRATES
================================================================================

asi-evolve speaks 12+ providers with a single CLI surface. The provider
flag is the only thing that changes between runs. The loop, the prompts,
the eval contract — all identical.

Pick whichever provider matches your account:
  * --provider minimax      → export MINIMAX_API_KEY
  * --provider openai       → export OPENAI_API_KEY
  * --provider anthropic    → export ANTHROPIC_API_KEY
  * --provider google       → export GOOGLE_API_KEY
  * --provider deepseek     → export DEEPSEEK_API_KEY

================================================================================
USAGE
================================================================================

    export MINIMAX_API_KEY=sk-...        # or any of the above
    python examples/04_cross_provider.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from asi_evolve.runner import Runner, RunOptions


# Each entry: (env-var-name, provider-flag, base-url, model)
PROVIDERS = [
    ("MINIMAX_API_KEY", "minimax", "https://api.minimax.io/v1", "MiniMax-M3"),
    ("OPENAI_API_KEY",  "openai",  "https://api.openai.com/v1", "gpt-4o"),
    ("ANTHROPIC_API_KEY", "anthropic", "https://api.anthropic.com", "claude-3-5-sonnet-latest"),
    ("DEEPSEEK_API_KEY", "deepseek", "https://api.deepseek.com/v1", "deepseek-chat"),
]


def main() -> int:
    import asi_evolve
    demo = Path(asi_evolve.__file__).parent / "_vendor" / "ASI_Evolve" / "experiments" / "circle_packing_demo"

    chosen = next(
        ((env, prov, url, mdl) for env, prov, url, mdl in PROVIDERS
         if os.environ.get(env)),
        None,
    )
    if chosen is None:
        print("Set one of:", ", ".join(env for env, *_ in PROVIDERS), file=sys.stderr)
        return 2
    env_name, provider, base_url, model = chosen
    api_key = os.environ[env_name]

    options = RunOptions(
        name=f"example-04-{provider}",
        problem=demo / "input.md",
        initial_program=demo / "initial_program",
        evaluator=demo / "evaluator.py",
        eval_script=demo / "eval.sh",
        provider=provider,
        base_url=base_url,
        api_key=api_key,
        model=model,
        max_rounds=1,
        max_consecutive_connection_failures=3,
        output_dir=Path(f"./runs/example-04-{provider}"),
    )

    reason = Runner(options).run()
    print(f"[example-04] {provider}: {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
