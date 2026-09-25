"""Tests for asi_evolve.providers — cross-provider detection and content preprocessing."""
import re
import pytest

from asi_evolve.providers import (
    detect_provider,
    provider_config,
    strip_think_block,
    preprocess_response,
    THINK_BLOCK_RE,
)


class TestDetectProvider:
    """detect_provider() must classify base_urls correctly."""

    def test_minimax(self):
        assert detect_provider("https://api.minimax.io/v1") == "minimax"

    def test_minimax_variants(self):
        assert detect_provider("https://API.MINIMAX.IO/v1/chat/completions") == "minimax"

    def test_openai(self):
        assert detect_provider("https://api.openai.com/v1") == "openai"

    def test_anthropic(self):
        assert detect_provider("https://api.anthropic.com/v1") == "anthropic"
        assert detect_provider("https://api.anthropic.com") == "anthropic"

    def test_google(self):
        assert detect_provider("https://generativelanguage.googleapis.com/v1beta/openai") == "google"

    def test_openrouter(self):
        assert detect_provider("https://openrouter.ai/api/v1") == "openrouter"

    def test_xai(self):
        assert detect_provider("https://api.x.ai/v1") == "xai"

    def test_deepseek(self):
        assert detect_provider("https://api.deepseek.com/v1") == "deepseek"

    def test_mistral(self):
        assert detect_provider("https://api.mistral.ai/v1") == "mistral"

    def test_local_ollama(self):
        # Ollama default port (11434) is detected as 'ollama' specifically
        assert detect_provider("http://localhost:11434/v1") == "ollama"
        assert detect_provider("http://127.0.0.1:11434/v1") == "ollama"

    def test_local_lmstudio(self):
        # LM Studio default port (1234)
        assert detect_provider("http://localhost:1234/v1") == "lmstudio"

    def test_local_llamacpp(self):
        # llama.cpp server default port (8080)
        assert detect_provider("http://localhost:8080") == "llamacpp"
        assert detect_provider("http://localhost:8080/v1") == "llamacpp"

    def test_local_vllm(self):
        # vLLM default port (8000)
        assert detect_provider("http://localhost:8000/v1") == "vllm"

    def test_local_koboldcpp(self):
        # KoboldCpp default port (5001 alt)
        assert detect_provider("http://localhost:5001/v1") == "koboldcpp"

    def test_local_textgen(self):
        # text-generation-webui (oobabooga) default port is 7860
        assert detect_provider("http://localhost:7860") == "textgen"

    def test_local_catchall(self):
        # Any localhost URL we don't recognize falls to generic 'local'
        assert detect_provider("http://localhost:9999/v1") == "local"
        assert detect_provider("http://localhost:9999") == "local"
        assert detect_provider("http://127.0.0.1:7777/v1") == "local"

    def test_unknown_falls_back(self):
        # Generic OpenAI-compat (not a known provider)
        assert detect_provider("https://my-custom-inference.com/v1") == "openai-compat"

    def test_none_defaults_to_openai(self):
        assert detect_provider(None) == "openai"
        assert detect_provider("") == "openai"

    def test_provider_explicit_override(self):
        """User can force --provider even if auto-detect would pick something else."""
        # 11434 is Ollama by default, but user can force lmstudio if they
        # set LM Studio to listen on 11434
        # (This test is conceptual — actual override happens via the CLI
        # --provider flag, not via the detect function. detect() just
        # returns the URL-based guess.)
        assert detect_provider("http://localhost:11434/v1") == "ollama"

    def test_local_provider_configs(self):
        """Each local family gets a sensible default model."""
        pc_ollama = provider_config("ollama", "http://localhost:11434/v1")
        assert pc_ollama.family == "ollama"
        assert pc_ollama.default_model  # non-empty

        pc_lms = provider_config("lmstudio", "http://localhost:1234/v1")
        assert pc_lms.family == "lmstudio"

        pc_vllm = provider_config("vllm", "http://localhost:8000/v1")
        assert pc_vllm.family == "vllm"

        pc_cpp = provider_config("llamacpp", "http://localhost:8080")
        assert pc_cpp.family == "llamacpp"


class TestProviderConfig:
    """provider_config() must return sensible defaults per family."""

    def test_minimax_config(self):
        pc = provider_config("minimax", "https://api.minimax.io/v1")
        assert pc.family == "minimax"
        assert pc.default_model == "MiniMax-M3"
        assert pc.supports_thinking is True
        assert pc.thinking_values == ("low", "high")
        assert pc.default_max_tokens >= 16384

    def test_openai_config(self):
        pc = provider_config("openai", "https://api.openai.com/v1")
        assert pc.family == "openai"
        assert pc.default_model == "gpt-4o"
        assert pc.supports_thinking is False

    def test_anthropic_config(self):
        pc = provider_config("anthropic", "https://api.anthropic.com/v1")
        assert pc.family == "anthropic"
        assert "claude" in pc.default_model
        assert pc.supports_json_mode is True

    def test_local_config(self):
        pc = provider_config("local", "http://localhost:11434/v1")
        assert pc.family == "local"
        assert pc.supports_json_mode is True


class TestThinkBlockStripper:
    """strip_think_block() must cleanly remove <think>...</think> blocks."""

    def test_basic(self):
        s = "<think>I'm thinking</think>The answer is 42."
        assert strip_think_block(s) == "The answer is 42."

    def test_multiline_think(self):
        s = "<think>\nLine 1\nLine 2\nLine 3\n</think>\nThe answer."
        assert strip_think_block(s) == "The answer."

    def test_no_think_block(self):
        s = "Just a normal response."
        assert strip_think_block(s) == "Just a normal response."

    def test_empty(self):
        assert strip_think_block("") == ""
        assert strip_think_block(None) is None

    def test_only_think_block(self):
        # Edge case: MiniMax sometimes returns just thinking + nothing else
        s = "<think>The user wants me to write code.\n</think>"
        assert strip_think_block(s) == ""

    def test_multiple_think_blocks(self):
        s = "<think>one</think>response1<think>two</think>response2"
        assert strip_think_block(s) == "response1response2"

    def test_unclosed_think_does_not_eat_answer(self):
        # If a model forgets to close its think block, our regex shouldn't
        # consume the entire response. Non-greedy match means this case
        # leaves content after the partial think block. We assert non-empty.
        s = "<think>partial thinking without closure...here is my answer"
        out = strip_think_block(s)
        # The unclosed block remains — that's safe behavior
        assert "answer" in out or "thinking" in out

    def test_think_with_json_payload(self):
        # Critical: JSON-mode responses often have think + json
        s = '<think>Let me compute this.</think>\n{"answer": 42}'
        out = strip_think_block(s)
        assert '"answer": 42' in out

    def test_regex_pattern_compiled(self):
        # The regex must be compiled and DOTALL (so .*? matches across lines)
        assert isinstance(THINK_BLOCK_RE, re.Pattern)
        assert THINK_BLOCK_RE.flags & re.DOTALL


class TestPreprocessResponse:
    """preprocess_response() must be a no-op for providers that don't need it."""

    def test_minimax_strips(self):
        s = "<think>thinking</think>The result"
        assert preprocess_response(s, "minimax") == "The result"

    def test_local_strips(self):
        s = "<think>thinking</think>The result"
        assert preprocess_response(s, "local") == "The result"

    def test_openai_passthrough(self):
        # OpenAI GPT-4 doesn't add thinking blocks; we shouldn't strip
        s = "<think>do not strip me</think>Hello"
        assert preprocess_response(s, "openai") == s

    def test_anthropic_passthrough(self):
        s = "Hello world"
        assert preprocess_response(s, "anthropic") == s

    def test_empty(self):
        assert preprocess_response("", "minimax") == ""
        assert preprocess_response(None, "minimax") is None
