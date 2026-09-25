"""Provider detection + content preprocessing for cross-provider LLM calls.

asi-evolve's vendored LLMClient is OpenAI-compatible out of the box, but each
provider has its own quirks around JSON mode, thinking blocks, and content
post-processing. This module handles:

  1. Detection: figure out which provider family a given base_url points to.
  2. Defaults: per-provider default model, sampling defaults.
  3. Content preprocessing: strip `<think>...</think>` blocks (MiniMax-M3 prepends
     them to every response) so the upstream JSON parser sees clean content.

The wrapper rewires LLMClient.call() through `_maybe_strip_think` so every
provider that uses thinking tokens automatically works.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

# Re: thinking parameter location. MiniMax's OpenAI-compat layer accepts
# `thinking` as a TOP-LEVEL field, not nested in `extra_body`. We verified
# this with curl on 2026-09-24. Other providers may differ.
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


@dataclass
class ProviderConfig:
    """A detected provider family + its operational defaults."""
    family: str                    # canonical key
    base_url: str
    default_model: str
    supports_json_mode: bool = True
    supports_top_p: bool = True
    default_temperature: float = 0.0
    default_top_p: float = 0.8
    default_max_tokens: int = 16384
    # Per-call read timeout in seconds. Local servers: 60s (fail fast on
    # wedged local processes). MiniMax: 240s (long-thinking calls can
    # legitimately take 60-180s). Anthropic: 600s (SDK caps at 10min for
    # non-streaming Messages API).
    default_request_timeout: int = 180
    supports_thinking: bool = False        # provider-specific thinking-effort dial
    thinking_field: str = "thinking"        # field name in request body
    thinking_values: tuple[str, ...] = ()   # valid effort values


# Detection table: known base-url substrings -> provider family.
# Order matters — most-specific patterns first so e.g. "11434" (Ollama's
# default port) matches before the generic "localhost" rule.
_BASE_URL_PATTERNS = [
    ("api.openai.com",       "openai"),
    ("anthropic.com",        "anthropic"),
    ("googleapis.com",       "google"),
    ("openrouter.ai",        "openrouter"),
    ("api.x.ai",             "xai"),
    ("api.deepseek.com",     "deepseek"),
    ("api.mistral.ai",       "mistral"),
    ("api.together.xyz",     "together"),
    ("api.groq.com",         "groq"),
    ("api.fireworks.ai",     "fireworks"),
    ("api.minimax.io",       "minimax"),
    # Local-model servers — each has a distinctive default port/path.
    # User can run any of these and asi-evolve auto-detects from the URL.
    # NOTE: order matters. More-specific port matches come first. If two
    # servers share a default port (e.g. KoboldCpp and text-gen both use
    # 5001), the FIRST listed wins. Use --provider=... to force a specific
    # server type if you run a less-common tool on a non-default port.
    ("11434",                "ollama"),       # Ollama default (http://localhost:11434/v1)
    ("1234",                 "lmstudio"),     # LM Studio default (http://localhost:1234/v1)
    ("8080",                 "llamacpp"),     # llama.cpp server default (http://localhost:8080)
    ("8000",                 "vllm"),         # vLLM default (http://localhost:8000/v1)
    ("5001",                 "koboldcpp"),    # KoboldCpp default (5001 alt)
    ("7860",                 "textgen"),      # text-generation-webui (oobabooga) default
    ("localhost",            "local"),        # catch-all for any localhost URL
    ("127.0.0.1",            "local"),        # same, IPv4
]

# Provider family -> defaults
#
# `default_request_timeout` is per-call read timeout. Provider choice
# changes the long-call ceiling:
#   - Anthropic SDK pins 10 min (10*60s) — anything longer throws ValueError
#     up-front; non-streaming Messages API requests > 10min are illegal.
#   - MiniMax doesn't publish a ceiling; long-thinking calls take 19s in our
#     probe, but production runs report 60-180s. Use 240s as a sane headroom
#     that fails fast on hung sockets.
#   - Google Gemini uses 600s for max thinking configs.
#   - Local-model servers should respond in <30s; anything longer means the
#     local process is wedged.
#   - All others use 180s as a sane middle ground (covers reasoning calls,
#     fails fast on socket hangs).
_DEFAULTS: dict[str, dict] = {
    "openai": {
        "default_model": "gpt-4o",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 16384,
        "default_request_timeout": 180,
        "supports_json_mode": True,
    },
    "minimax": {
        "default_model": "MiniMax-M3",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 32768,
        "default_request_timeout": 240,
        "supports_json_mode": True,
        "supports_thinking": True,
        "thinking_values": ("low", "high"),
    },
    "anthropic": {
        "default_model": "claude-sonnet-4-5",
        "default_temperature": 0.0,
        "default_top_p": 1.0,           # ignored by Anthropic anyway
        "default_max_tokens": 8192,     # Anthropic requires max_tokens
        "default_request_timeout": 600,  # Anthropic SDK caps 10min on non-streaming
        "supports_json_mode": True,
        "supports_thinking": True,       # Anthropic has documented thinking.budget_tokens
    },
    "google": {
        "default_model": "gemini-2.5-pro",
        "default_temperature": 0.0,
        "default_top_p": 0.95,
        "default_max_tokens": 16384,
        "default_request_timeout": 600,  # Gemini long-context calls can take minutes
    },
    "openrouter": {
        "default_model": "anthropic/claude-sonnet-4-5",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 16384,
        "default_request_timeout": 240,  # OpenRouter routes to multiple backends
    },
    "xai": {
        "default_model": "grok-3",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 16384,
        "default_request_timeout": 180,
    },
    "deepseek": {
        "default_model": "deepseek-chat",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 16384,
        "default_request_timeout": 180,
    },
    "mistral": {
        "default_model": "mistral-large-latest",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 16384,
        "default_request_timeout": 180,
    },
    "together": {
        "default_model": "meta-llama/Llama-3.1-70B-Instruct",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 16384,
        "default_request_timeout": 180,
    },
    "groq": {
        "default_model": "llama-3.1-70b-versatile",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 16384,
        "default_request_timeout": 60,    # Groq is fast; long calls = wedged
    },
    "fireworks": {
        "default_model": "accounts/fireworks/models/llama-v3p1-70b-instruct",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 16384,
        "default_request_timeout": 180,
    },
    "local": {
        "default_model": "llama3.1:8b",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 8192,
        "default_request_timeout": 60,    # Local servers hang fast if wedged
    },
    "ollama": {
        # Ollama serves OpenAI-compatible API on port 11434 by default.
        # Run `ollama pull llama3.1:8b` then `ollama serve`.
        # User must specify --model with their pulled model tag, e.g.
        # --model "qwen2.5-coder:32b" or "deepseek-coder-v2:16b".
        "default_model": "llama3.1:8b",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 8192,
        "default_request_timeout": 60,    # Local — fail fast on wedged ollama
    },
    "lmstudio": {
        # LM Studio exposes an OpenAI-compatible server on port 1234.
        # User picks the model in the LM Studio GUI; --model must match
        # the loaded model's identifier (often empty string or "local-model").
        "default_model": "local-model",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 8192,
        "default_request_timeout": 60,
    },
    "llamacpp": {
        # llama.cpp server (`./server -m model.gguf --port 8080`) exposes
        # an OpenAI-compatible API at port 8080. Model name in --model
        # is often blank or "gpt-3.5-turbo" (alias).
        "default_model": "gpt-3.5-turbo",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 8192,
        "default_request_timeout": 60,
    },
    "vllm": {
        # vLLM (`vllm serve <model> --port 8000`) uses the model id from
        # HuggingFace, e.g. "meta-llama/Llama-3.1-8B-Instruct".
        "default_model": "meta-llama/Llama-3.1-8B-Instruct",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 8192,
        "default_request_timeout": 60,
    },
    "koboldcpp": {
        # KoboldCpp is a KoboldAI-compatible server on port 5001 typically.
        # Has partial OpenAI-compat at /v1.
        "default_model": "koboldcpp",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 4096,
        "default_request_timeout": 60,
    },
    "textgen": {
        # text-generation-webui (oobabooga) with --api flag exposes
        # an OpenAI-compat endpoint on port 5001.
        "default_model": "text-generation-webui",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 4096,
        "default_request_timeout": 60,
    },
    "openai-compat": {       # generic OpenAI wire format
        "default_model": "gpt-4o-mini",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 16384,
        "default_request_timeout": 180,
    },
}


def detect_provider(base_url: Optional[str]) -> str:
    """Return a provider family key from a base URL.

    Returns 'openai' if base_url is None or doesn't match a known pattern.
    """
    if not base_url:
        return "openai"
    b = base_url.lower()
    for substr, family in _BASE_URL_PATTERNS:
        if substr in b:
            return family
    return "openai-compat"


def provider_config(family: str, base_url: str) -> ProviderConfig:
    """Build a ProviderConfig for a given family, with sane defaults."""
    defaults = _DEFAULTS.get(family, _DEFAULTS["openai-compat"])
    return ProviderConfig(
        family=family,
        base_url=base_url,
        default_model=defaults["default_model"],
        default_temperature=defaults["default_temperature"],
        default_top_p=defaults["default_top_p"],
        default_max_tokens=defaults["default_max_tokens"],
        default_request_timeout=defaults.get("default_request_timeout", 180),
        supports_json_mode=defaults.get("supports_json_mode", True),
        supports_top_p=family != "anthropic",
        supports_thinking=defaults.get("supports_thinking", False),
        thinking_field="thinking",
        thinking_values=tuple(defaults.get("thinking_values", ())),
    )


def strip_think_block(content: str) -> str:
    """Strip `<think>...</think>` blocks from response content.

    Some providers (notably MiniMax-M3) prepend a thinking block to every
    response. The upstream ASI_Evolve JSON parser expects raw content, so
    this must be stripped before the parser sees it.
    """
    if not content:
        return content
    return THINK_BLOCK_RE.sub("", content)


def preprocess_response(content: str, family: str) -> str:
    """Provider-specific response preprocessing.

    Currently just strips think blocks. Hook for future provider-specific
    cleanup (e.g. Anthropic's XML wrapper stripping, Google's safety-filter
    fallbacks).
    """
    if family in ("minimax", "local", "openai-compat"):
        # Models with explicit thinking modes
        return strip_think_block(content)
    return content
