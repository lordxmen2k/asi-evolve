"""Mock LLM provider that generates deterministic but evolving responses.

The framework's LLMClient calls `self.client.chat.completions.create(**params)`
and expects a response with `.choices[0].message.content` and `.usage.{prompt,
completion,total}_tokens`. We patch the LLMClient instance entirely (not the
HTTP layer) so the rest of the pipeline runs unchanged.

What the mock does:
* Round 0 (initial node) — no LLM call needed, just code from initial_program.
* Round 1+: 2 LLM calls per round — researcher (extract_tags with <name>,
  <motivation>, <code>) and analyzer (extract_tags with <analysis>).
* Manager is off by default; no other LLM calls.
* Engineer does NO LLM call (it just writes the code file and runs the eval).

So we only need to handle `extract_tags`. We feed back valid XML to drive
the pipeline forward, with monotonically improving code (each round's
code edits the previous one slightly to nudge the score higher), and
the analyzer returns a fixed observation string.

Tests can assert:
* multiple LLM calls happened
* the experiment_dir database has N+1 nodes (initial + rounds)
* best score improved monotonically (or hit plateau)
* researcher-mode full produces the right tags
* duplicate detection fires when the LLM emits byte-identical code

This is the same shape the framework expects when run on a real provider.
We bypass the HTTP layer entirely — no network, no 9-minute retry budget.

Unit tests live in tests/test_mock_e2e.py. The mock provider itself lives
here so it can be reused by hand-tunable interactive scripts.
"""
from __future__ import annotations

import json
import os
import re
import textwrap
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional


# ---------- response shapes ----------


@dataclass
class _MockUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class _MockMessage:
    content: str = ""


@dataclass
class _MockChoice:
    message: _MockMessage = field(default_factory=_MockMessage)
    finish_reason: str = "stop"


@dataclass
class _MockResponse:
    choices: List[_MockChoice]
    usage: _MockUsage


class _MockCompletions:
    def __init__(self, owner: "MockProvider"):
        self._owner = owner

    def create(self, **params):
        return self._owner._dispatch(params)


class _MockChat:
    def __init__(self, owner: "MockProvider"):
        self.completions = _MockCompletions(owner)


class _MockInnerClient:
    """Stand-in for `openai.OpenAI` — exposes .chat.completions.create."""

    def __init__(self, owner: "MockProvider"):
        self.chat = _MockChat(owner)
        # The framework never calls anything else on the client, but
        # if it ever does, that's a useful surface for debugging.


# ---------- the mock provider ----------


# A small callable signature each script can install. The default
# behaviour is "researcher produces improvements, analyzer returns
# a fixed observation". Tests can override either via `set_*` hooks
# or by swapping the `respond` attribute on the instance.
RespondFn = Callable[["MockProvider", dict, int], dict]


def _default_researcher(provider: "MockProvider", params: dict, call_idx: int) -> dict:
    """Return a researcher response with <name>, <motivation>, <code>.

    Default behaviour: pick from the loaded real-output corpus (loaded
    from upstream GAIR-NLP/ASI-Evolve or the user's /workspace/attachments/).
    Falls back to mutating the parent code if the corpus is empty.
    """
    # round_idx == call_idx // 2 because 2 LLM calls per round (researcher, analyzer)
    round_idx = call_idx // 2
    corpus = provider.corpus
    if corpus:
        from tests.manual.real_outputs import pick_real_researcher_response, researcher_xml_for
        out = pick_real_researcher_response(corpus, call_idx)
        # Apply forced_code override if the test set it
        if provider.forced_code is not None:
            out = type(out)(
                name=out.name, motivation=out.motivation,
                code=provider.forced_code, source=out.source,
            )
        return {
            "content": researcher_xml_for(out),
            "completion_tokens": max(200, len(out.code) // 4),
        }
    parent = provider.parent_code or _DEFAULT_PARENT_SEED
    mutated = provider.mutate(parent, round_idx)
    return {
        "content": (
            "<name>Mock Improvement v{r}</name>\n"
            "<motivation>Round {r} mutation: improved pack-a-density.</motivation>\n"
            "<code>{code}</code>\n"
        ).format(r=round_idx + 1, code=mutated),
        "completion_tokens": 200,
    }


def _default_analyzer(provider: "MockProvider", params: dict, call_idx: int) -> dict:
    """Return an analyzer response with <analysis>...</analysis>.

    Uses real-output templates (varied per round) so each round has a
    distinct analysis string. Falls back to a static string if imports
    fail.
    """
    round_idx = (call_idx - 1) // 2  # analyzer is the 2nd call per round
    try:
        from tests.manual.real_outputs import analyzer_xml_for
        return {
            "content": analyzer_xml_for(round_idx),
            "completion_tokens": 80,
        }
    except Exception:
        return {
            "content": (
                "<analysis>Round {r}: this iteration refines the packing "
                "strategy, increasing the circle density by adding tighter "
                "boundary handling.</analysis>\n"
            ).format(r=round_idx + 1),
            "completion_tokens": 80,
        }


_DEFAULT_PARENT_SEED = textwrap.dedent('''\
    """Mock initial circle packing — placeholder for testing."""
    import numpy as np

    def construct_packing():
        """Return (centers, radii, sum_of_radii)."""
        centers = np.array([[0.1, 0.1], [0.9, 0.9]])
        radii = np.array([0.05, 0.05])
        return centers, radii, radii.sum()
''').strip()


class MockProvider:
    """Patches a real LLMClient instance so all chat() calls return
    deterministic synthetic responses. Records every call for assertions.

    Usage:
        provider = MockProvider()
        provider.attach_to(client)  # LLMClient instance
        ... drive pipeline ...
        assert provider.call_count == expected
    """

    def __init__(self, corpus: Optional[list] = None):
        self.calls: List[dict] = []
        self.parent_code: Optional[str] = None
        # corpus of real-output candidates; if empty, mock falls back
        # to mutating parent_code by 1 line each round.
        self.corpus: list = corpus or []
        # dispatch table: call_name (set by framework) -> response fn
        self.respond_researcher: RespondFn = _default_researcher
        self.respond_analyzer: RespondFn = _default_analyzer
        # monotonically incrementing counter so each call gets a unique id
        self._lock = threading.Lock()
        self._call_idx = 0
        # test hook: when set, always emit this code regardless of mutate()
        # (lets duplicate-detection tests force the same bytes every round)
        self.forced_code: Optional[str] = None
        # connection-failure injection: fail-on specific call indices,
        # with a specific exception class
        self._fail_on_calls: set = set()
        self._fail_with: type = ConnectionError

    # attach to a real LLMClient
    def attach_to(self, llm_client) -> None:
        """Replace llm_client.client with our mock inner client.
        Also reset its resilience counters so they don't trip on us.
        """
        llm_client.client = _MockInnerClient(self)
        llm_client.consecutive_connection_failures = 0
        llm_client._circuit_breaker_tripped = False
        llm_client.retry_times = 1  # don't retry — fail fast in tests

    # the dispatcher — decides which agent we're serving based on call_name
    def _dispatch(self, params: dict) -> _MockResponse:
        with self._lock:
            self._call_idx += 1
            call_idx = self._call_idx

        # Inspect the prompt for tags the framework sets. The exact
        # format is "call_name": "<agent>" but actually the framework
        # passes it as a kwarg. We can also sniff system/messages.
        call_name = (params.get("call_name")
                     or self._sniff_call_name(params.get("messages") or []))
        messages = params.get("messages") or []
        prompt_tokens = sum(len(m.get("content", "")) for m in messages) // 4

        # Connection-failure injection: if this call index is in the
        # fail-on-call list, raise an APIConnectionError-like exception.
        # The framework's retry loop will catch it; the LLMClient's
        # _is_connection_error helper bumps consecutive_connection_failures.
        if self._fail_on_calls and call_idx in self._fail_on_calls:
            self.calls.append({
                "call_idx": call_idx,
                "call_name": call_name,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": 0,
                "content": "[connection failure injected]",
                "full_content": "",
                "error": self._fail_with,
            })
            raise self._make_connection_error(self._fail_with)

        if call_name and call_name.startswith("researcher"):
            resp = self.respond_researcher(self, params, call_idx)
        elif call_name and call_name.startswith("analyzer"):
            resp = self.respond_analyzer(self, params, call_idx)
        elif call_name and call_name.startswith("manager"):
            # Manager is optional; default to a benign result.
            resp = {
                "content": "<plan>Use the parent code as-is.</plan>",
                "completion_tokens": 20,
            }
        else:
            # Unknown call — return a harmless empty result so the pipeline
            # keeps going and the test can assert on call names later.
            resp = {"content": "<analysis>(unknown call)</analysis>",
                    "completion_tokens": 10}

        content = resp["content"]
        completion_tokens = resp.get("completion_tokens", 0)
        usage = _MockUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
        choice = _MockChoice(message=_MockMessage(content=content))
        response = _MockResponse(choices=[choice], usage=usage)

        self.calls.append({
            "call_idx": call_idx,
            "call_name": call_name,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": completion_tokens,
            "content": content[:80],
            "full_content": content,  # untruncated, for assertions / debugging
        })
        time.sleep(0.001)  # simulate a tiny bit of latency
        return response

    @staticmethod
    def _sniff_call_name(messages):
        """If call_name wasn't supplied, sniff the system/first message.

        The framework's `generate(prompt, system_prompt=...)` packs both
        into messages. The Researcher prompt starts with 'You are an
        expert mathematician' for circle packing, the Analyzer starts
        with 'You are an experiment analyst'. We use distinctive
        prefixes that hold across experiments.
        """
        joined = "\n".join((m.get("content") or "") for m in messages).lower()
        head = joined[:1500]
        if "experiment analyst" in head:
            return "analyzer"
        if "expert mathematician" in head or "expert engineer" in head or "expert coder" in head:
            return "researcher_diff"
        if "expert researcher" in head:
            return "researcher_diff"
        if "you are a" in head and ("code" in head or "constructor" in head):
            return "researcher_full"
        if "current code" in head and "current results" in head:
            return "analyzer"
        return None

    @property
    def call_count(self) -> int:
        return len(self.calls)

    def calls_with_name(self, prefix: str) -> List[dict]:
        return [c for c in self.calls
                if (c["call_name"] or "").startswith(prefix)]

    def fail_calls(self, call_indices: List[int], exc: type = ConnectionError) -> None:
        """Mark the given call indices so they raise `exc` instead of returning
        a normal response. Used for circuit-breaker tests."""
        self._fail_on_calls = set(call_indices)
        self._fail_with = exc

    def fail_calls_starting_at(self, start_idx: int, count: int, exc: type = ConnectionError) -> None:
        """Fail `count` consecutive calls starting at `start_idx`."""
        self.fail_calls(list(range(start_idx, start_idx + count)), exc)

    @staticmethod
    def _make_connection_error(exc_class: type) -> BaseException:
        """Build a connection-error-like exception.

        The framework's _is_connection_error checks for:
        - openai.APIConnectionError (class-name match)
        - any exception whose module starts with httpx / httpcore
        We try both shapes so the test exercises the full matcher.
        """
        try:
            if exc_class is None or exc_class is ConnectionError:
                # Simulate an httpx-wrapped openai.APIConnectionError
                import httpx
                return httpx.RemoteProtocolError("simulated server disconnect")
            if exc_class.__module__.startswith("openai"):
                return exc_class("simulated", request=None)
            return exc_class("simulated connection failure")
        except Exception:
            # Last-resort fallback
            return ConnectionError("simulated connection failure")

    def mutate(self, parent: str, round_idx: int) -> str:
        """Produce a slightly-different `parent` so rounds aren't identical.

        Default strategy: bump one constant in the code (a no-op for tests,
        but enough to make duplicate-detection stay dormant). If forced_code
        is set, return that instead (used by duplicate-detection test).
        """
        if self.forced_code is not None:
            return self.forced_code
        # Replace the first numeric literal with a new value = round_idx + 1
        # (regex-based, won't break most simple code).
        if round_idx == 0 or not parent:
            return parent
        new_constant = round_idx * 2
        return re.sub(
            r"(\d+\.\d+)",
            lambda m: f"{new_constant:.1f}" if m.group(1) == m.group(1) else m.group(0),
            parent,
            count=1,
        )
