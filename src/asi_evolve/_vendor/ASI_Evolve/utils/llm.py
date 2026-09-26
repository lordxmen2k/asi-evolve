"""LLM client utilities."""

import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from datetime import datetime

from openai import OpenAI

from .logger import get_logger
from .structures import LLMResponse


def _is_connection_error(exc: BaseException) -> bool:
    """
    Return True if ``exc`` looks like a transport-layer connection failure
    (TCP reset, RemoteProtocolError, ConnectionError, etc.) rather than an
    application-layer error (4xx, 5xx with body, JSON parse, etc.).

    We match by class name to avoid forcing an import-time dependency on
    httpx/httpcore from this module — and because OpenAI's
    ``APIConnectionError`` wraps both native socket errors and httpx's
    ``RemoteProtocolError``.
    """
    cls_name = type(exc).__name__
    if cls_name == "APIConnectionError":
        return True
    # OpenAI SDK wraps network errors under openai.APIConnectionError, but
    # some legacy paths can leak httpx/httpcore exceptions directly. Cover
    # those too so we don't accidentally classify them as "success".
    module = type(exc).__module__
    if module.startswith("httpx") or module.startswith("httpcore"):
        return True
    return False


class CircuitBreakerTripped(Exception):
    """Raised by `LLMClient.chat()` when the connection-failure counter has
    tripped the user-configured circuit breaker. The runner catches this
    to break out of `pipeline.run()` immediately instead of waiting for
    the next loop boundary.
    """
    pass


class LLMClient:
    """
    Thin wrapper over an OpenAI-compatible chat-completions client.

    Features:
    - Retry handling
    - Optional JSON mode
    - Per-step call logging
    - Support for arbitrary extra API parameters
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4",
        timeout: int = 120,
        connect_timeout: float = 5.0,
        write_timeout: float = 10.0,
        read_timeout: float = 120.0,
        retry_times: int = 3,
        retry_delay: int = 5,
        max_retries: int = 2,
        **extra_params,
    ):
        """
        Args:
            api_key: API key.
            base_url: API base URL.
            model: Default model.
            timeout: Request timeout in seconds.
            retry_times: Number of retry attempts.
            retry_delay: Delay between retries in seconds.
            **extra_params: Extra API parameters such as temperature or max_tokens.
        """
        self.model = model
        self.timeout = timeout
        self.retry_times = retry_times
        self.retry_delay = retry_delay
        self.extra_params = extra_params

        # v0.1.4 patch: pass a custom httpx client that disables connection
        # keepalive AND sets explicit per-phase timeouts.
        #
        # Keepalive (max_keepalive_connections=0): the default OpenAI SDK
        # client pools connections and reuses them across calls. On Windows
        # + long-running sessions a connection can go half-open (firewall
        # idle timeout, VPN reconnect, sleep/wake), the kernel thinks it's
        # alive, httpx tries to read on it, and the read blocks forever
        # because no FIN/RST ever arrives. Setting max_keepalive_connections=0
        # forces every request to open a fresh TCP connection — slower
        # (~30ms handshake per call) but no wedged sockets. The user's
        # ollama run hung in [Analyzer] for 5+ minutes because of this;
        # ollama itself was fine (curl worked instantly).
        #
        # Per-phase timeouts (connect/read/write/pool): the OpenAI SDK
        # default OpenAI() timeout is a single int that applies to every
        # phase. That means a 60s timeout gives you 60s for the TLS
        # handshake AND 60s for the response — too tight for long-thinking
        # calls (MiniMax-M3 takes 19s for a real probe prompt; we need
        # headroom for 60-180s legit calls). We split it:
        #   connect=5s — fails fast if the host is unreachable
        #   read=120s — covers normal + long-thinking calls
        #   write=10s — generous; we don't send much
        #   pool=10s — generous; we don't pool connections
        # If a call exceeds read=120s, the wrapper should give up and
        # treat it as a connection failure (it'll trip the circuit
        # breaker). For MiniMax calls that genuinely take 180s, pass
        # --request-timeout=240 (CLI option below).
        try:
            import httpx as _httpx
            from openai import DefaultHttpxClient
            # DefaultHttpxClient wraps a Config so we can override the
            # Timeout split. Falls back gracefully if openai SDK < 1.50.
            try:
                self.client = OpenAI(
                    api_key=api_key,
                    base_url=base_url,
                    timeout=timeout,
                    max_retries=max_retries,
                    http_client=DefaultHttpxClient(
                        timeout=_httpx.Timeout(
                            connect=connect_timeout,
                            read=read_timeout,
                            write=write_timeout,
                            pool=write_timeout,
                        ),
                        limits=_httpx.Limits(
                            max_connections=8,
                            max_keepalive_connections=0,
                            keepalive_expiry=0,
                        ),
                    ),
                )
            except (ImportError, AttributeError, TypeError):
                # OpenAI SDK too old for DefaultHttpxClient — fall back
                # to plain httpx.Client (works on every SDK version since
                # openai>=1.0).
                self.client = OpenAI(
                    api_key=api_key,
                    base_url=base_url,
                    timeout=timeout,
                    max_retries=max_retries,
                    http_client=_httpx.Client(
                        timeout=_httpx.Timeout(
                            connect=connect_timeout,
                            read=read_timeout,
                            write=write_timeout,
                            pool=write_timeout,
                        ),
                        limits=_httpx.Limits(
                            max_connections=8,
                            max_keepalive_connections=0,
                            keepalive_expiry=0,
                        ),
                    ),
                )
        except ImportError:
            # httpx not available — fall back to defaults. User will
            # hit the wedged-socket bug on long runs, but at least
            # the wrapper still works.
            self.client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=timeout,
                max_retries=max_retries,
            )

        self.logger = get_logger()
        self._thread_local = threading.local()

        # asi-evolve v0.1.4 resilience knobs
        self.inter_call_delay_seconds: float = 0.0
        self.consecutive_connection_failures: int = 0
        self._circuit_breaker_tripped: bool = False
        # callback invoked ONCE when a connection failure pushes the counter
        # past a user-supplied threshold. Set by asi_evolve.runner.Runner.
        self.connection_failure_handler = None

    def set_log_dir(self, log_dir: Optional[Path]):
        """
        Set the log directory for the current worker/thread.

        Args:
            log_dir: Directory to store LLM call logs, or `None` to disable.
        """
        if log_dir:
            log_dir = Path(log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            self._thread_local.log_dir = log_dir
            self._thread_local.call_counter = 0
        else:
            self._thread_local.log_dir = None
            self._thread_local.call_counter = 0

    def _get_log_dir(self) -> Optional[Path]:
        """Return the active thread-local log directory."""
        return getattr(self._thread_local, "log_dir", None)

    def _get_call_counter(self) -> int:
        """Return the active thread-local call counter."""
        return getattr(self._thread_local, "call_counter", 0)

    def _increment_call_counter(self):
        """Increment the thread-local call counter."""
        if not hasattr(self._thread_local, "call_counter"):
            self._thread_local.call_counter = 0
        self._thread_local.call_counter += 1

    def chat(
        self,
        messages: List[Dict[str, str]],
        json_mode: bool = False,
        model: Optional[str] = None,
        call_name: Optional[str] = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Send a chat-completions request.

        Args:
            messages: Chat messages.
            json_mode: Whether to request a JSON object response.
            model: Optional model override.
            call_name: Optional label for call logging.
            **kwargs: Request-level overrides.

        Returns:
            Structured `LLMResponse`.
        """
        params = {
            "model": model or self.model,
            "messages": messages,
            **self.extra_params,
            **kwargs,
        }

        if json_mode:
            params["response_format"] = {"type": "json_object"}

        last_error = None
        for attempt in range(self.retry_times):
            # asi-evolve v0.1.4: check the soft-stop flag at the top of every
            # retry. On Windows + Git Bash, Ctrl-C often can't interrupt a
            # blocking C-level httpx call, but the signal handler still runs
            # between attempts. Polling here means Ctrl-C exits within one
            # retry_delay window (default 60s) instead of hanging the entire
            # 9-minute retry budget.
            if getattr(self, "_stop_requested", False):
                raise KeyboardInterrupt("asi-evolve: stop requested (Ctrl-C)")

            try:
                start_time = time.time()
                response = self.client.chat.completions.create(**params)
                call_time = time.time() - start_time

                content = response.choices[0].message.content or ""

                usage = {}
                if response.usage:
                    usage = {
                        "prompt_tokens": response.usage.prompt_tokens or 0,
                        "completion_tokens": response.usage.completion_tokens or 0,
                        "total_tokens": response.usage.total_tokens or 0,
                    }

                result = LLMResponse(
                    content=content,
                    raw_response=response,
                    usage=usage,
                    model=params["model"],
                    call_time=call_time,
                )

                self.logger.log_llm_call({
                    "model": params["model"],
                    "usage": usage,
                    "call_time": call_time,
                })

                log_dir = self._get_log_dir()
                if log_dir:
                    self._log_call_to_file(messages, result, call_name, attempt)

                # asi-evolve v0.1.4: successful call resets the connection-failure
                # counter (we use the OpenAI SDK's APIConnectionError, which covers
                # both TCP/connection drops and httpx RemoteProtocolError).
                self.consecutive_connection_failures = 0
                if self.inter_call_delay_seconds > 0:
                    time.sleep(self.inter_call_delay_seconds)

                return result

            except Exception as e:
                last_error = e
                self.logger.warning(
                    f"LLM call failed (attempt {attempt + 1}/{self.retry_times}): {e}"
                )
                if attempt < self.retry_times - 1:
                    time.sleep(self.retry_delay)

        # All retries exhausted. If the underlying error is an APIConnectionError,
        # bump the counter and notify the runner (if a handler is registered).
        if last_error is not None and _is_connection_error(last_error):
            self.consecutive_connection_failures += 1
            if self.connection_failure_handler is not None:
                try:
                    self.connection_failure_handler(
                        count=self.consecutive_connection_failures,
                        error=last_error,
                    )
                except Exception as cb_err:  # pragma: no cover - defensive
                    self.logger.warning(
                        f"connection_failure_handler raised: {cb_err}"
                    )
            # If the handler tripped the circuit breaker (via the runner's
            # `request_stop()` setting `_stop_requested`), re-raise as a
            # CircuitBreakerTripped so the surrounding pipeline.run() exits
            # immediately instead of waiting for the loop boundary.
            if getattr(self, "_circuit_breaker_tripped", False):
                raise CircuitBreakerTripped(
                    f"{self.consecutive_connection_failures} consecutive "
                    f"API connection failures (threshold reached)"
                )

        raise last_error

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        json_mode: bool = False,
        call_name: Optional[str] = None,
        **kwargs,
    ) -> LLMResponse:
        """
        Convenience wrapper for a single user prompt.

        Args:
            prompt: User prompt.
            system_prompt: Optional system prompt.
            json_mode: Whether to request JSON output.
            call_name: Optional label for call logging.
            **kwargs: Additional request overrides.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        return self.chat(messages, json_mode=json_mode, call_name=call_name, **kwargs)

    def extract_tags(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        call_name: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Extract XML-like tags from an LLM response.

        Example:
            <name>...</name>
            <motivation>...</motivation>

        asi-evolve v0.1.4 patch: tolerate missing opening `<` on some tags.
        MiniMax-M3 occasionally drops a single angle bracket (returns
        ``analysis>...</analysis>`` instead of ``<analysis>...</analysis>``)
        — likely a sampling quirk where one position's "<" gets dropped.
        We detect this shape and reconstruct the missing "<" so the tag
        still extracts cleanly.
        """
        response = self.generate(prompt, system_prompt, json_mode=False, call_name=call_name, **kwargs)
        content = response.content.strip()

        result = {}

        tag_pattern = r"<(\w+)>"
        pos = 0
        while True:
            match = re.search(tag_pattern, content[pos:])
            if not match:
                # Fallback: look for `name>` (no opening <) as a heuristic
                # the LLM dropped the '<' on the opening tag. Only fires
                # if we still have a closing tag and the bare word looks
                # like a tag-name (alphanumeric).
                bare = re.search(
                    r"(?:^|\n)\s*(\w+)>(?=\s*\S)",
                    content[pos:],
                )
                if not bare:
                    break
                # Synthesize the missing '<'
                synthesized = f"<{bare.group(1)}>"
                # Rebuild content with the synthesized opening tag
                insert_pos = pos + bare.start()
                # Find the actual 'name>' position
                name_open_pos = pos + bare.end() - len(f"{bare.group(1)}>")
                content = (
                    content[:name_open_pos]
                    + synthesized
                    + content[name_open_pos + len(f"{bare.group(1)}>"):]
                )
                # Continue the main loop
                continue

            tag_name = match.group(1)
            tag_start = pos + match.end()

            end_tag = f"</{tag_name}>"
            end_pos = content.find(end_tag, tag_start)

            if end_pos == -1:
                pos = tag_start
                continue

            tag_content = content[tag_start:end_pos].strip()
            result[tag_name] = tag_content
            pos = end_pos + len(end_tag)

        if not result:
            self.logger.error("Failed to extract tags from response")
            # Sanitize content for cp1252 console output on Windows.
            # Replace non-encodable chars with '?' so the logger doesn't
            # crash with UnicodeEncodeError mid-run. The full content
            # is still in evolve.log via the file handler (UTF-8 mode).
            safe_content = content[:1000].encode(
                "ascii", "replace"
            ).decode("ascii", "replace")
            self.logger.error(f"Response content (full, {len(content)} chars):\n{safe_content}...")
            raise ValueError("No valid tags found in LLM response")

        self.logger.debug(f"Extracted {len(result)} tags: {list(result.keys())}")
        return result

    def _log_call_to_file(
        self,
        messages: List[Dict[str, str]],
        response: LLMResponse,
        call_name: Optional[str],
        attempt: int,
    ):
        """Persist one LLM call to a JSON log file."""
        log_dir = self._get_log_dir()
        if not log_dir:
            return

        self._increment_call_counter()
        call_counter = self._get_call_counter()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

        if call_name:
            filename = f"llm_call_{call_counter:03d}_{call_name}_{timestamp}.json"
        else:
            filename = f"llm_call_{call_counter:03d}_{timestamp}.json"

        log_file = log_dir / filename

        log_data = {
            "call_number": call_counter,
            "timestamp": datetime.now().isoformat(),
            "call_name": call_name,
            "attempt": attempt + 1,
            "model": response.model,
            "usage": response.usage,
            "call_time": response.call_time,
            "messages": messages,
            "response": {
                "content": response.content,
                "finish_reason": response.raw_response.choices[0].finish_reason if response.raw_response.choices else None,
            },
        }

        try:
            with open(log_file, "w", encoding="utf-8") as f:
                json.dump(log_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            self.logger.warning(f"Failed to write LLM call log: {e}")


def create_llm_client(config: Dict[str, Any]) -> LLMClient:
    """Create an `LLMClient` from the top-level config dictionary."""
    api_config = config.get("api", {})

    framework_keys = {"provider", "base_url", "api_key", "model", "timeout", "retry_times", "retry_delay"}

    framework_params = {
        "api_key": api_config.get("api_key", "EMPTY"),
        "base_url": api_config.get("base_url", "https://api.openai.com/v1"),
        "model": api_config.get("model", "default"),
        "timeout": api_config.get("timeout", 120),
        "retry_times": api_config.get("retry_times", 3),
        "retry_delay": api_config.get("retry_delay", 5),
    }

    extra_params = {k: v for k, v in api_config.items() if k not in framework_keys}

    return LLMClient(**framework_params, **extra_params)
