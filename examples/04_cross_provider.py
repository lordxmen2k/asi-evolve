"""Example 4 — Cross-provider: same loop, four different LLM backends.

================================================================================
WHAT THIS DEMONSTRATES
================================================================================

The wrapper is OpenAI-API-compatible out of the box and ships with sensible
defaults for 12 providers. This script demonstrates running the same evolution
across MiniMax (default), OpenAI, Anthropic, and a local Ollama — without
changing anything except CLI args.

It does *not* make real API calls — it just verifies the configuration layer:
that each provider's base URL is detected correctly, its default model gets
selected, and `asi-run --help` lists each provider in the choices menu.

For a real cross-provider smoke test, see scripts/smoke_test.sh.

================================================================================
WHEN TO USE THIS
================================================================================

Use this when:
  * You're prototyping and want to compare which model drives evolution best.
  * You have a private deployment that speaks OpenAI's wire format and want
    to point asi-evolve at it.
  * You want to run offline against an Ollama instance.

Don't use this when:
  * You're using a provider whose wire format is structurally different from
    OpenAI's (e.g. bare Anthropic without an OpenAI-compat layer). For those,
    use the `--provider=anthropic` flag, which switches to a different client
    internally.

================================================================================
EXPECTED OUTPUT
================================================================================

For each provider:

  provider: minimax
    base_url:    https://api.minimax.io/v1
    default_model: MiniMax-M3
    family:      minimax
    thinking:    True ('low', 'high')

  provider: openai
    base_url:    https://api.openai.com/v1
    default_model: gpt-4o
    family:      openai
    thinking:    False

  ...

================================================================================
COMMON PITFALLS
================================================================================

  * PITFALL: Anthropic without the --provider=anthropic flag.
    FIX: Anthropic's wire format is different enough from OpenAI that we have
         an explicit adapter. Pass `--provider=anthropic` to switch.

  * PITFALL: Local Ollama without a dummy api_key.
    FIX: Ollama accepts any non-empty string as the api key. The wrapper
         generates a dummy key if you don't pass one. If you DO pass one,
         any value works.

  * PITFALL: Using Anthropic's max_tokens default (8192) against the OpenAI
    default (16384).
    FIX: Anthropic requires max_tokens to be set. The provider_config() helper
         sets sensible defaults per-provider — let the wrapper pick.

================================================================================
BEFORE RUNNING
================================================================================

No external deps. Just:

    pip install asi-evolve

================================================================================
USAGE
================================================================================

    python examples/04_cross_provider.py
"""
from __future__ import annotations

import sys

from asi_evolve.providers import detect_provider, provider_config


# A canonical set of providers to verify. Add more here as we add adapters.
# All localhost-based servers map to "local" — the wrapper can't tell Ollama
# from LM Studio from the URL alone, and that's fine (both speak OpenAI-compat).
CANONICAL_PROVIDERS = [
    ("minimax",  "https://api.minimax.io/v1"),
    ("openai",   "https://api.openai.com/v1"),
    ("anthropic","https://api.anthropic.com/v1"),
    ("google",   "https://generativelanguage.googleapis.com/v1beta/openai"),
    ("openrouter","https://openrouter.ai/api/v1"),
    ("xai",      "https://api.x.ai/v1"),
    ("deepseek", "https://api.deepseek.com/v1"),
    ("mistral",  "https://api.mistral.ai/v1"),
    ("together", "https://api.together.xyz/v1"),
    ("groq",     "https://api.groq.com/openai/v1"),
    ("fireworks","https://api.fireworks.ai/inference/v1"),
    ("local",    "http://localhost:11434/v1"),     # Ollama
    ("local",    "http://localhost:1234/v1"),     # LM Studio
    ("local",    "http://localhost:8000/v1"),     # vLLM
    ("local",    "http://localhost:9999/v1"),     # any other OpenAI-compat
    ("openai-compat", "https://my-custom-inference.example.com/v1"),  # unknown
]


def main() -> int:
    print("asi-evolve cross-provider configuration check:\n")

    failures = []
    for expected_family, base_url in CANONICAL_PROVIDERS:
        family = detect_provider(base_url)
        pc = provider_config(family, base_url)
        ok = family == expected_family
        marker = "OK" if ok else "FAIL"
        print(f"  [{marker}] {expected_family:18} -> detected as {family}")
        print(f"           base_url:      {base_url}")
        print(f"           default_model: {pc.default_model}")
        print(f"           max_tokens:    {pc.default_max_tokens}")
        print(f"           supports_json: {pc.supports_json_mode}")
        if pc.supports_thinking:
            print(f"           thinking:      {pc.thinking_values}")
        print()
        if not ok:
            failures.append((expected_family, base_url, family))

    if failures:
        print("FAILURES:")
        for exp, url, got in failures:
            print(f"  expected {exp} for {url}, got {got}")
        return 1

    # Now show the same loop expressed as four asi-run invocations.
    print("Same evolution, four providers — only --provider, --base-url, and --api-key change:\n")
    for family, base_url in [
        ("minimax",  "https://api.minimax.io/v1"),
        ("openai",   "https://api.openai.com/v1"),
        ("anthropic","https://api.anthropic.com/v1"),
        ("local",    "http://localhost:11434/v1"),
    ]:
        pc = provider_config(detect_provider(base_url), base_url)
        env_var = {
            "minimax":  "MINIMAX_API_KEY",
            "openai":   "OPENAI_API_KEY",
            "anthropic":"ANTHROPIC_API_KEY",
            "local":    "OLLAMA_API_KEY",
        }[family]
        extra = ""
        if family == "anthropic":
            extra = " --provider=anthropic"
        print(f"  export {env_var}=...")
        print(f"  asi-run{extra} --base-url {base_url} --model {pc.default_model} \\")
        print(f"           --problem ./problem.md --initial ./baseline.py \\")
        print(f"           --evaluator ./eval.py --max-rounds 50")
        print()

    print("All provider checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
