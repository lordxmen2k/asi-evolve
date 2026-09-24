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
    supports_thinking: bool = False        # provider-specific thinking-effort dial
    thinking_field: str = "thinking"        # field name in request body
    thinking_values: tuple[str, ...] = ()   # valid effort values


# Detection table: known base-url substrings -> provider family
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
    ("localhost",            "local"),
    ("127.0.0.1",            "local"),
]

# Provider family -> defaults
_DEFAULTS: dict[str, dict] = {
    "openai": {
        "default_model": "gpt-4o",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 16384,
        "supports_json_mode": True,
    },
    "minimax": {
        "default_model": "MiniMax-M3",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 32768,
        "supports_json_mode": True,
        "supports_thinking": True,
        "thinking_values": ("low", "high"),
    },
    "anthropic": {
        "default_model": "claude-sonnet-4-5",
        "default_temperature": 0.0,
        "default_top_p": 1.0,           # ignored by Anthropic anyway
        "default_max_tokens": 8192,     # Anthropic requires max_tokens
        "supports_json_mode": True,
    },
    "google": {
        "default_model": "gemini-2.5-pro",
        "default_temperature": 0.0,
        "default_top_p": 0.95,
        "default_max_tokens": 16384,
    },
    "openrouter": {
        "default_model": "anthropic/claude-sonnet-4-5",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 16384,
    },
    "xai": {
        "default_model": "grok-3",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 16384,
    },
    "deepseek": {
        "default_model": "deepseek-chat",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 16384,
    },
    "mistral": {
        "default_model": "mistral-large-latest",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 16384,
    },
    "together": {
        "default_model": "meta-llama/Llama-3.1-70B-Instruct",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 16384,
    },
    "groq": {
        "default_model": "llama-3.1-70b-versatile",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 16384,
    },
    "fireworks": {
        "default_model": "accounts/fireworks/models/llama-v3p1-70b-instruct",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 16384,
    },
    "local": {
        "default_model": "llama3.1:8b",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 8192,
    },
    "openai-compat": {       # generic OpenAI wire format
        "default_model": "gpt-4o-mini",
        "default_temperature": 0.0,
        "default_top_p": 0.8,
        "default_max_tokens": 16384,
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
