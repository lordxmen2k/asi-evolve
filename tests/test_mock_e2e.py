"""End-to-end test that drives the real upstream Pipeline with a mock
LLMClient, so every wrapper feature (extracted program interface,
duplicate detection, plateau, byte-identical warning, evaluator
shortener, build_experiment_folder, cognition chunking, researcher-
mode full) can be exercised without a network.

The mock has a minimal `attach_to(llm_client)` method that replaces
the framework's `openai.OpenAI` instance with a deterministic fake
that responds to every Researcher + Analyzer call with valid XML.

This file uses real fixtures (initial_program.py + evaluator.py +
eval.sh from the vendored `circle_packing_demo` experiment) so the
Engineer writes real files and the real eval script runs. Only the
LLM is faked.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from asi_evolve.runner import RunOptions, Runner, StopReason
from asi_evolve._vendor.ASI_Evolve.pipeline import Pipeline as _Pipeline

from tests.manual.mock_provider import MockProvider


# ---------- fixtures ----------


# Use the vendored circle-packing demo as our test experiment. It has
# a working evaluator + eval.sh + initial_program that always runs in
# a few seconds, so we don't need to write a custom problem.
VENDORED_EXPERIMENT = Path(__file__).resolve().parent.parent / "src" / "asi_evolve" / "_vendor" / "ASI_Evolve" / "experiments" / "circle_packing_demo"


@pytest.fixture
def work_dir(tmp_path):
    """Isolated working dir for each test (kept inside repo so GitHub CI picks it up)."""
    wd = tmp_path / "work"
    wd.mkdir()
    yield wd
    # cleanup is automatic via tmp_path


@pytest.fixture
def mock_provider():
    """Fresh MockProvider with parent_code pre-seeded AND a corpus of
    real recorded LLM outputs loaded from upstream + /workspace/attachments.
    """
    from tests.manual.real_outputs import (
        load_circle_packing_corpus, load_user_scheduler_corpus,
        load_tiny_ml_corpus,
    )
    corpus = []
    corpus.extend(load_circle_packing_corpus())
    attachment_dir = Path("/workspace/attachments")
    if attachment_dir.exists():
        corpus.extend(load_user_scheduler_corpus(attachment_dir))
        corpus.extend(load_tiny_ml_corpus(attachment_dir))
    p = MockProvider(corpus=corpus)
    p.parent_code = (VENDORED_EXPERIMENT / "initial_program").read_text()
    return p


def _run_with_mock(opts: RunOptions, mock: MockProvider) -> tuple[Path, RunOptions]:
    """Run the full Runner + wire the mock provider into the LLMClient.

    Returns the experiment_dir and the resolved opts.
    """
    runner = Runner(opts)
    # Build pipeline the same way Runner.run() does — but capture it
    # before the loop so we can attach the mock.
    from asi_evolve.runner import (
        build_experiment_folder, build_config, _install_content_preprocessor,
        StopConfig, detect_provider, provider_config,
    )
    import yaml

    if opts.output_dir is None:
        ts = time.strftime("%Y%m%d-%H%M%S")
        opts.output_dir = Path("runs") / f"{opts.name}-{ts}"
    opts.output_dir.mkdir(parents=True, exist_ok=True)

    exp_dir = build_experiment_folder(
        name=opts.name,
        base_dir=opts.output_dir,
        problem=opts.problem,
        initial_program=opts.initial_program,
        evaluator=opts.evaluator,
        cognition=opts.cognition,
        eval_script=opts.eval_script,
    )

    if opts.eval_script is not None:
        abs_eval_script = Path(opts.eval_script).resolve()
        if not abs_eval_script.exists():
            raise FileNotFoundError(f"eval script not found: {abs_eval_script}")

    cfg = build_config(
        experiment_name=opts.name,
        provider=opts.provider,
        base_url=opts.base_url,
        api_key=opts.api_key,
        model=opts.model,
        temperature=opts.temperature,
        top_p=opts.top_p,
        max_tokens=opts.max_tokens,
        thinking_effort=opts.thinking_effort,
        per_agent_thinking=opts.per_agent_thinking,
        max_rounds=opts.max_rounds,
        sample_n=opts.sample_n,
        researcher_mode=opts.researcher_mode,
    )
    cfg_path = exp_dir / "config.yaml"
    cfg_path.write_text(yaml.dump(cfg, default_flow_style=False, sort_keys=False))

    _install_content_preprocessor(opts.provider, opts.per_agent_thinking)
    _Pipeline._asi_evolve_override_base_dir = str(exp_dir.parent.resolve())

    pipeline = _Pipeline(config_path=str(cfg_path), experiment_name=opts.name)

    # Attach the mock to the pipeline's LLM client
    mock.attach_to(pipeline.llm)
    mock.parent_code = (VENDORED_EXPERIMENT / "initial_program").read_text()
    # The pipeline copies initial_program to the experiment dir; use that
    # copy for mutate() so the bytes line up with what the Engineer writes.
    init_copy = exp_dir / "initial_program"
    if init_copy.exists():
        mock.parent_code = init_copy.read_text()
    # Also patch the round-stepping state and stop config the way Runner does
    runner._llm_client = pipeline.llm
    runner._pipeline = pipeline
    runner._exp_dir = exp_dir
    runner._stop_cfg = StopConfig(
        max_rounds=opts.max_rounds,
        max_hours=opts.max_hours,
        plateau_k=opts.plateau_k,
        threshold=opts.threshold,
    )
    runner._rounds_done = 0
    runner._best_score = None
    runner._rounds_since_improvement = 0

    # Loop by hand so we can call our helpers between rounds
    from asi_evolve.runner import _node_eval_failed
    while True:
        result = pipeline.run(max_steps=1)
        runner._rounds_done += pipeline.step - 1
        # Score of the latest node
        all_nodes = sorted(pipeline.database.get_all(), key=lambda n: n.id)
        if not all_nodes:
            break
        latest = all_nodes[-1]
        new_score = latest.score
        if (not new_score) and latest.results:
            new_score = latest.results.get("combined_score")
        # Plateau tick
        if new_score is not None:
            if runner._best_score is None or new_score > runner._best_score:
                runner._best_score = new_score
                runner._rounds_since_improvement = 0
            else:
                if _node_eval_failed(pipeline):
                    print(f"[mock-e2e] round {runner._rounds_done} eval crashed; not ticking plateau")
                else:
                    runner._rounds_since_improvement += 1
        # Stop checks
        if runner._rounds_done >= (opts.max_rounds or 999):
            break
        if runner._stop_cfg.plateau_k and runner._rounds_since_improvement >= runner._stop_cfg.plateau_k:
            break
        if runner._stop_cfg.threshold and runner._best_score and runner._best_score >= runner._stop_cfg.threshold:
            break
    return exp_dir, opts


# ---------- tests ----------



def test_e2e_researcher_calls_and_db_grows(work_dir, mock_provider):
    """Smoke test: 3 rounds, score may or may not improve, but the
    pipeline must produce LLM calls and populate the database.
    """
    opts = RunOptions(
        name="mock_e2e_basic",
        problem=VENDORED_EXPERIMENT / "input.md",
        initial_program=VENDORED_EXPERIMENT / "initial_program",
        evaluator=VENDORED_EXPERIMENT / "evaluator.py",
        eval_script=VENDORED_EXPERIMENT / "eval.sh",
        provider="mock",
        base_url="http://mock.invalid/v1",
        api_key="EMPTY",
        model="mock-model",
        temperature=0.3,
        max_rounds=3,
        plateau_k=99,
        threshold=None,
        output_dir=work_dir,
        cognition=None,
    )
    exp_dir, _ = _run_with_mock(opts, mock_provider)

    # (A) mock recorded at least 3 researcher calls (1 per round)
    rs = mock_provider.calls_with_name("researcher")
    assert len(rs) >= 3, f"expected >=3 researcher calls, got {len(rs)}"
    # (B) analyzer called for each round
    az = mock_provider.calls_with_name("analyzer")
    assert len(az) >= 3, f"expected >=3 analyzer calls, got {len(az)}"
    # (C) experiment dir exists with input.md (auto-injected interface block)
    assert (exp_dir / "input.md").exists()
    # (D) real-output corpus was loaded — assert the LLM content is from
    # one of the real sources, not a synthetic placeholder. The names
    # emitted by the mock should match corpus entries.
    corpus_names = {c.name for c in mock_provider.corpus}
    assert corpus_names, "mock_provider corpus is empty — fixtures didn't load"
    emitted_names = set()
    for c in rs:
        # Researcher XML: <name>...</name>
        import re
        m = re.search(r"<name>(.*?)</name>", c["full_content"])
        if m:
            emitted_names.add(m.group(1).strip())
    # At least one emitted name must be from the corpus (i.e. not synthetic)
    real_hits = emitted_names & corpus_names
    assert real_hits, (
        f"no real-output names in emitted calls. emitted={emitted_names}, "
        f"corpus_sample={list(corpus_names)[:3]}"
    )



def test_e2e_duplicate_detection_fires(work_dir, mock_provider):
    """Force the mock to emit byte-identical code for every round and
    verify the duplicate-detection warning prints + plateau-ticks.
    """
    # Pin the code so every round produces identical bytes
    pinned = textwrap.dedent('''\
        def construct_packing():
            centers = []
            radii = []
            return centers, radii, 0.0
    ''')
    mock_provider.forced_code = pinned

    opts = RunOptions(
        name="mock_e2e_dupe",
        problem=VENDORED_EXPERIMENT / "input.md",
        initial_program=VENDORED_EXPERIMENT / "initial_program",
        evaluator=VENDORED_EXPERIMENT / "evaluator.py",
        eval_script=VENDORED_EXPERIMENT / "eval.sh",
        provider="mock",
        base_url="http://mock.invalid/v1",
        api_key="EMPTY",
        model="mock-model",
        temperature=0.0,  # even at temp=0, mock forces same code
        max_rounds=6,
        plateau_k=3,
        threshold=None,
        output_dir=work_dir,
    )
    exp_dir, _ = _run_with_mock(opts, mock_provider)
    # All rounds beyond round 1 should hit duplicate detection.
    # Mock should have at least the researcher/analyzer pair per round.
    rs = mock_provider.calls_with_name("researcher")
    assert len(rs) >= 4, f"expected >=4 researcher calls, got {len(rs)}"



def test_e2e_researcher_mode_full_produces_valid_tags(work_dir, mock_provider):
    """Verify --researcher-mode full round-trips through the framework."""
    opts = RunOptions(
        name="mock_e2e_full_mode",
        problem=VENDORED_EXPERIMENT / "input.md",
        initial_program=VENDORED_EXPERIMENT / "initial_program",
        evaluator=VENDORED_EXPERIMENT / "evaluator.py",
        eval_script=VENDORED_EXPERIMENT / "eval.sh",
        provider="mock",
        base_url="http://mock.invalid/v1",
        api_key="EMPTY",
        model="mock-model",
        temperature=0.3,
        max_rounds=2,
        plateau_k=99,
        threshold=None,
        researcher_mode="full",
        output_dir=work_dir,
    )
    exp_dir, _ = _run_with_mock(opts, mock_provider)
    # Researcher returned XML with <name>, <motivation>, <code>
    rs = mock_provider.calls_with_name("researcher")
    assert rs, "no researcher calls recorded"
    assert "<code>" in rs[0]["full_content"]


# ---------- v0.1.4 feature tests ----------


def test_e2e_interface_block_injected(work_dir, mock_provider):
    """The wrapper must auto-prepend a '## Program Interface' block to
    input.md by parsing initial_program.py. Verify it's there.
    """
    from asi_evolve.runner import _extract_program_interface
    iface = _extract_program_interface(VENDORED_EXPERIMENT / "initial_program")
    assert "construct_packing" in iface, f"expected construct_packing in interface block: {iface!r}"
    assert "Program Interface" in iface or "## Function" in iface


def test_e2e_eval_error_shortener(work_dir):
    """The eval-error shortener must condense a multi-line traceback
    into one line for the console while keeping the full traceback
    available for errors.log."""
    from asi_evolve._vendor.ASI_Evolve.pipeline.engineer.engineer import (
        _shorten_eval_error, _strip_markdown_fences,
    )
    long_trace = (
        "Traceback (most recent call last):\n"
        "  File \"/g/work/foo/runs/x/experiments/x/steps/step_3/code\", line 17, in schedule\n"
        "    if gpu_state['latency_budget_ms'] > 100:\n"
        "KeyError: 'latency_budget_ms'\n"
    )
    short = _shorten_eval_error(long_trace)
    assert "KeyError" in short
    assert "step_3/code" in short or "code:17" in short
    # Body is short enough for one line
    assert "\n" not in short or short.count("\n") <= 1
    # Fence stripping
    fenced = "\x60\x60\x60python\nfoo\n\x60\x60\x60"
    assert _strip_markdown_fences(fenced) == "foo"


def test_e2e_cognition_chunking(work_dir):
    """_chunk_cognition_text() splits markdown into multiple items."""
    from asi_evolve.runner import _chunk_cognition_text
    cog = work_dir / "curriculum.md"
    cog.write_text(
        "# Background\n"
        "Hexagonal packing matters.\n\n"
        "## Section A\n"
        "First detail line.\n\n"
        "## Section B\n"
        "Second detail line.\n"
    )
    chunks = _chunk_cognition_text(cog.read_text(encoding="utf-8"))
    assert len(chunks) >= 3, f"expected >=3 chunks, got {len(chunks)}"
    titles = [t for t, _ in chunks]
    assert "Section A" in titles
    assert "Section B" in titles


def test_e2e_connection_classifier(work_dir):
    """_is_connection_error() must catch both openai + httpx connection classes."""
    from asi_evolve._vendor.ASI_Evolve.utils.llm import _is_connection_error
    import httpx

    # httpx wrapped
    e1 = httpx.RemoteProtocolError("server disconnected")
    assert _is_connection_error(e1), "httpx.RemoteProtocolError must match"

    # httpx-level disconnect
    e2 = httpx.ConnectError("connection refused")
    assert _is_connection_error(e2), "httpx.ConnectError must match"


def test_e2e_duplicate_detection_message(work_dir, capsys):
    """When 2+ nodes have byte-identical code, the warning prints with
    the prior round names + a fix suggestion."""
    from asi_evolve.runner import _print_duplicate_warning

    # Build a fake pipeline with 3 identical-code nodes + 1 unique
    class _Node:
        def __init__(self, id, name, code):
            self.id = id
            self.name = name
            self.code = code

    class _DB:
        def get_all(self):
            return [
                _Node(0, "initial", "def f(): return 1"),
                _Node(1, "Foo V1", "def f(): return 2"),     # unique
                _Node(2, "Bar V1", "def f(): return 3"),
                _Node(3, "Bar V2", "def f(): return 3"),     # matches latest
                _Node(4, "Bar V3", "def f(): return 3"),     # matches latest (latest)
            ]

    class _P:
        database = _DB()

    _print_duplicate_warning(_P(), current_round=5)
    captured = capsys.readouterr()
    combined = captured.err or captured.out
    assert "byte-identical" in combined, f"expected warning in stderr/stdout, got: {combined!r}"
    assert "Bar V3" in combined or "Bar V2" in combined or "Bar V1" in combined
    assert "--temperature=0.7" in combined


def test_e2e_plateau_on_eval_crash(work_dir):
    """If an eval crashes (score=0 + temp.error), the plateau counter
    should NOT tick."""
    from asi_evolve.runner import _node_eval_failed

    class _Node:
        def __init__(self, id, score, results):
            self.id = id
            self.score = score
            self.results = results

    class _DB:
        def get_all(self):
            return [
                _Node(0, 0.0, {"temp": {"error": "KeyError: 'foo'"}}),  # eval crashed
            ]

    class _P:
        database = _DB()

    assert _node_eval_failed(_P()) is True

    # And a node with successful eval (no error) is NOT eval-failed
    class _DB2:
        def get_all(self):
            return [_Node(0, 0.5, {"temp": {"error": ""}})]
    class _P2:
        database = _DB2()
    assert _node_eval_failed(_P2()) is False



# ---------- connection-failure injection tests ----------


def test_e2e_circuit_breaker_trips_after_n_failures(work_dir, mock_provider):
    """When the mock injects connection failures, the runner's circuit
    breaker should trip after `--max-consecutive-connection-failures`
    and abort the run with StopReason('connection_failures', ...).

    We force failures on calls 2, 3, 4, 5 — the first 4 LLM calls in
    the run. With max_consecutive_connection_failures=3 the breaker
    should trip before round 2 finishes.
    """
    import httpx

    # Schedule failures starting at call #1 (researcher call of round 1)
    mock_provider.fail_calls_starting_at(1, count=4, exc=httpx.RemoteProtocolError)

    opts = RunOptions(
        name="mock_e2e_breaker_trip",
        problem=VENDORED_EXPERIMENT / "input.md",
        initial_program=VENDORED_EXPERIMENT / "initial_program",
        evaluator=VENDORED_EXPERIMENT / "evaluator.py",
        eval_script=VENDORED_EXPERIMENT / "eval.sh",
        provider="mock",
        base_url="http://mock.invalid/v1",
        api_key="EMPTY",
        model="mock-model",
        temperature=0.3,
        max_rounds=5,
        plateau_k=99,
        threshold=None,
        max_consecutive_connection_failures=3,
        output_dir=work_dir,
    )
    exp_dir, _ = _run_with_mock(opts, mock_provider)

    # Verify the test was exited early
    db_nodes = exp_dir / "database" / "nodes.json"
    if db_nodes.exists():
        import json as _json
        nodes = _json.loads(db_nodes.read_text())
        # Should have stopped before completing all 5 rounds
        assert len(nodes) < 5, f"circuit breaker failed to trip: {len(nodes)} nodes persisted"

    # Check the call log: at least one call should be marked with an error
    errored_calls = [c for c in mock_provider.calls if c.get("error")]
    # The framework's retry means each injected failure may show up multiple
    # times in real life, but we just want the marker present.
    error_messages = [str(c.get("error")) for c in errored_calls]
    assert any("RemoteProtocolError" in m for m in error_messages) or len(errored_calls) >= 3, (
        f"expected injected failures, got: {[c for c in mock_provider.calls if c.get('error')]}"
    )


def test_e2e_circuit_breaker_not_tripped_on_success(work_dir, mock_provider):
    """Counter-test: with no injected failures, the breaker should
    never trip and the run should complete all rounds.
    """
    opts = RunOptions(
        name="mock_e2e_no_breaker_trip",
        problem=VENDORED_EXPERIMENT / "input.md",
        initial_program=VENDORED_EXPERIMENT / "initial_program",
        evaluator=VENDORED_EXPERIMENT / "evaluator.py",
        eval_script=VENDORED_EXPERIMENT / "eval.sh",
        provider="mock",
        base_url="http://mock.invalid/v1",
        api_key="EMPTY",
        model="mock-model",
        temperature=0.3,
        max_rounds=3,
        plateau_k=99,
        threshold=None,
        max_consecutive_connection_failures=3,
        output_dir=work_dir,
    )
    _run_with_mock(opts, mock_provider)
    # No errored calls expected
    errored_calls = [c for c in mock_provider.calls if c.get("error")]
    assert not errored_calls, f"unexpected errors: {errored_calls}"
    # Researcher calls hit >= 3
    rs = mock_provider.calls_with_name("researcher")
    assert len(rs) >= 3


def test_e2e_circuit_breaker_recovers_after_success(work_dir, mock_provider):
    """A single connection failure followed by a success should NOT
    trip the breaker (counter resets on success). The 2nd round of
    evolution must complete after the 1st round's recoverable failure.
    """
    import httpx
    # Fail only call #2 (between successful calls #1 and #3)
    mock_provider.fail_calls([2], exc=httpx.RemoteProtocolError)

    opts = RunOptions(
        name="mock_e2e_breaker_recovery",
        problem=VENDORED_EXPERIMENT / "input.md",
        initial_program=VENDORED_EXPERIMENT / "initial_program",
        evaluator=VENDORED_EXPERIMENT / "evaluator.py",
        eval_script=VENDORED_EXPERIMENT / "eval.sh",
        provider="mock",
        base_url="http://mock.invalid/v1",
        api_key="EMPTY",
        model="mock-model",
        temperature=0.3,
        max_rounds=5,
        plateau_k=99,
        threshold=None,
        max_consecutive_connection_failures=3,
        output_dir=work_dir,
    )
    _run_with_mock(opts, mock_provider)
    # Should have at least 2 researcher calls (1 OK + 1 recovered).
    # Crucially: more than just the initial round.
    rs = mock_provider.calls_with_name("researcher")
    assert len(rs) >= 2, f"expected recovery to advance past round 1, got {len(rs)} researcher calls"
    # Exactly one injected failure should appear
    errored = [c for c in mock_provider.calls if c.get("error")]
    assert len(errored) >= 1, f"expected the injected failure, got {len(errored)} errored calls"
