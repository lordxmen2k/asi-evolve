"""Core runner for asi-evolve.

This is the thin orchestrator layer between the user-facing CLI and the
vendored upstream Pipeline. It does four things the upstream entrypoint
doesn't:

  1. Builds the upstream experiment folder layout from CLI flags
     (problem/initial/evaluator/cognition → experiments/<name>/...)
  2. Rewrites the config.yaml to point at the right provider, with
     per-agent thinking-effort config if applicable
  3. Wraps the LLM client so MiniMax `<think>` blocks get stripped
     before the upstream JSON parser sees them
  4. Implements stop conditions (plateau / max-hours / threshold / composite)
     that the upstream framework doesn't have

Everything else delegates to the vendored `Pipeline` class.
"""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Callable, Any, List

# Lazy imports — the vendored upstream pulls in faiss, torch, sentence-transformers
# which take ~20s to load. Defer to inside Runner.run() so --help stays fast.
# from asi_evolve._vendor.ASI_Evolve.pipeline import Pipeline   # lazy
from asi_evolve.providers import detect_provider, provider_config, preprocess_response


# ===========================================================================
# Experiment folder builder
# ===========================================================================

def build_experiment_folder(
    *,
    name: str,
    base_dir: Path,
    problem: str | Path,
    initial_program: str | Path,
    evaluator: str | Path,
    cognition: str | Path | None = None,
    eval_script: str | Path | None = None,
) -> Path:
    """Create an upstream-compatible experiment folder from CLI inputs.

    Upstream expects:
        experiments/<name>/
        ├── input.md           (problem description)
        ├── initial_program    (baseline code)
        ├── evaluator.py       (eval function)
        ├── init_cognition.py  (cognition store init)
        ├── eval.sh            (eval wrapper)
        ├── config.yaml        (merged config)
        └── prompts/           (per-experiment prompt overrides; optional)

    Returns the path to the experiment directory.
    """
    exp_dir = base_dir / "experiments" / name
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "steps").mkdir(exist_ok=True)

    # input.md — auto-prepend the extracted program interface so the LLM
    # knows what fields exist on the function parameters. Without this,
    # small local models (qwen2.5-coder, llama-3.1) invent fields like
    # "latency_budget_ms" that don't exist in the evaluator, and the
    # candidate crashes at runtime with a KeyError. The interface block
    # is appended to the user's problem.md, not replacing it.
    try:
        problem_text = Path(problem).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise FileNotFoundError(
            f"asi-evolve: input file not found: {problem}\n"
            f"  Tip: pass absolute paths or paths relative to the run dir."
        )
    interface_block = _extract_program_interface(initial_program)
    augmented_input = problem_text
    if interface_block:
        augmented_input = problem_text.rstrip() + "\n\n" + interface_block
    (exp_dir / "input.md").write_text(augmented_input, encoding="utf-8")

    # initial_program
    _copy_text_file(initial_program, exp_dir / "initial_program")

    # evaluator.py
    _copy_text_file(evaluator, exp_dir / "evaluator.py")

    # NOTE: init_cognition.py is no longer generated here. Upstream's
    # `Cognition` is populated by the user running `python init_cognition.py`
    # manually — and they almost never did. The wrapper now calls
    # `Runner._populate_cognition_store()` to do the same work in-process,
    # so the store is ready by the time Pipeline() is built.

    # eval.sh — wrapper around evaluator.py
    if eval_script is None:
        eval_script_text = (
            "#!/usr/bin/env bash\n"
            "set -e\n"
            f"python \"{exp_dir / 'evaluator.py'}\" \"$1\"\n"
        )
    else:
        # Copy the user's eval.sh verbatim
        eval_script_text = Path(eval_script).read_text()
    eval_sh_path = exp_dir / "eval.sh"
    eval_sh_path.write_text(eval_script_text)
    eval_sh_path.chmod(0o755)

    return exp_dir


def _copy_text_file(src: str | Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(
            f"asi-evolve: input file not found: {src}\n"
            f"  Tip: pass absolute paths or paths relative to the run dir."
        )
    if src.is_dir():
        raise IsADirectoryError(f"asi-evolve: expected file, got directory: {src}")
    shutil.copy2(src, dst)


def _thinking_budget_for(effort: Optional[str]) -> int:
    """Translate an effort level ('low' / 'high' / None) into a token budget.

    The MiniMax-M3 + Anthropic API both accept `thinking.budget_tokens` as
    the actual budget that controls how long the model thinks. A bare
    `effort` string is a sugar level: low=2k, medium=8k, high=24k.

    Verified against the live MiniMax API in
    tests/manual/probe_minimax.py (probe 2026-09-25):
    - budget=2048 → ~500ms response time (server validates budget)
    - budget=8192 → server begins to keep server connection open longer

    We send BOTH `effort` AND `budget_tokens` so whichever the provider
    honors, the value matches.
    """
    if effort is None:
        return 0
    return {
        "low":    2048,
        "medium": 8192,
        "high":   24576,
    }.get(effort, 2048)


def _extract_program_interface(initial_program: Path) -> str:
    """Extract the function signature and dict-key accesses from the
    initial program and return a markdown block the LLM can use.

    Without this, a 7B model on a small local LLM (qwen2.5-coder, llama-3.1)
    has to guess what fields exist on the function parameters just from
    reading the source. Worse, the LLM INVENTS new fields (e.g.
    `gpu_state["latency_budget_ms"]`) that don't actually exist in the
    evaluator, so the candidate crashes at runtime with a KeyError.

    What we extract:
    * Top-level `def schedule(...)` (or whatever the function name is)
      signature with all positional args + their inferred types
    * All `arg["key"]` and `arg.get("key")` accesses found in the
      function body — these are the valid dict keys the candidate
      must use, and the keys it must NOT touch are anything else.
    """
    src = Path(initial_program)
    if not src.exists():
        return ""
    try:
        code = src.read_text(encoding="utf-8")
    except Exception:
        return ""

    # 1. Parse the source code
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""

    # 2. Find the main function (heuristic: first top-level FunctionDef
    # whose name is not __main__, OR if there's exactly one, use it).
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name != "__main__"]
    if not funcs:
        # No function found at all — fall back to top-level statements
        return ""
    func = funcs[0]

    # 3. Build the signature string
    args_src = ast.unparse(func.args)
    sig_line = f"def {func.name}({args_src}):"

    # 4. Walk the function body looking for dict-key accesses.
    # We need to capture keys accessed via:
    #   (a) direct dict-index: gpu_state["memory_budget_gb"]
    #   (b) dict.get: footprints.get("model_id", default)
    #   (c) loop-var indexing inside a for-loop over an arg:
    #         for req in queue:
    #             req["model_id"]   →  this is a key on `queue`'s items
    # For (c), we track which loop variables are bound to which args
    # by inspecting `for x in y` patterns inside the function.
    arg_names = {a.arg for a in func.args.args}

    # Track loop var → source arg mappings
    loop_var_to_arg: dict[str, str] = {}
    for node in ast.walk(func):
        if isinstance(node, ast.For):
            if (isinstance(node.target, ast.Name)
                    and isinstance(node.iter, ast.Name)
                    and node.iter.id in arg_names):
                loop_var_to_arg[node.target.id] = node.iter.id

    key_accesses: dict[str, set[str]] = {a: set() for a in arg_names}

    _DICT_INDEX = re.compile(r'([a-zA-Z_][a-zA-Z_0-9]*)\s*\[\s*["\']([^"\']+)["\']\s*\]')
    _DICT_GET = re.compile(r'([a-zA-Z_][a-zA-Z_0-9]*)\s*\.get\s*\(\s*["\']([^"\']+)["\']')

    for line in code.splitlines():
        if line.strip().startswith("#"):
            continue
        for m in _DICT_INDEX.finditer(line):
            var, key = m.group(1), m.group(2)
            # Direct access on an arg
            if var in arg_names:
                key_accesses[var].add(key)
            # Access via a loop variable — attribute to that loop var's source arg
            elif var in loop_var_to_arg:
                key_accesses[loop_var_to_arg[var]].add(key)
        for m in _DICT_GET.finditer(line):
            var, key = m.group(1), m.group(2)
            if var in arg_names:
                key_accesses[var].add(key)
            elif var in loop_var_to_arg:
                key_accesses[loop_var_to_arg[var]].add(key)

    # 5. Render as markdown
    lines = ["## Program Interface (auto-extracted from initial_program.py)",
             "",
             "Your candidate MUST use the same function signature and the "
             "dict keys listed below. Anything not listed here is INVALID and "
             "will make your candidate crash at runtime with a KeyError.",
             "",
             f"**Signature**: `{sig_line}`",
             ""]
    for arg_name in arg_names:
        keys = sorted(key_accesses[arg_name])
        if keys:
            keys_str = ", ".join(f'`"{k}"`' for k in keys)
            lines.append(f"**{arg_name} keys**: {keys_str}")
        else:
            lines.append(f"**{arg_name}**: (no dict-key accesses found — "
                         "the parameter may be a list, scalar, or other type)")
    lines.append("")
    lines.append("**Return**: the function returns a value (your candidate "
                 "must also return a value of the same type).")
    lines.append("")
    return "\n".join(lines)


def _chunk_cognition_text(text: str, source_name: str = "") -> list[tuple[str, str]]:
    """Chunk a domain-knowledge text into fine-grained retrieval items.

    Splits on markdown headings first; for sections longer than ~1500
    characters (e.g. a single heading + N numbered rules), falls back to
    a numbered-list split so each rule becomes its own retrievable item.
    Last-resort is the whole file as one chunk so the store always has
    SOMETHING to search against.
    """
    import re
    sections = re.split(r"\n(?=#{1,6} )", text)
    out: list[tuple[str, str]] = []
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.split("\n")
        title = lines[0].lstrip("# ").strip() if lines and lines[0].startswith("#") else ""
        body_lines = lines[1:] if title else lines
        body = "\n".join(l for l in body_lines if l.strip()).strip()
        if not body:
            continue
        # Try numbered-list split FIRST regardless of body length. If the
        # body is one heading + N numbered rules (a common domain-knowledge
        # shape), each rule should be its own retrievable item.
        numbered = re.split(r"\n(?=\d+\.\s)", body)
        if len(numbered) > 1:
            for p in numbered:
                p = p.strip()
                if p and len(p) > 50:
                    out.append(((title or "") + " (item)", p))
            continue
        if len(body) <= 1500:
            out.append((title, body))
            continue
        # Body is big with no numbered structure — split on paragraph breaks.
        paras = [p.strip() for p in re.split(r"\n\n+", body) if p.strip()]
        for p in paras:
            if len(p) > 100:
                out.append((title, p))
    if not out:
        out.append(("", text.strip()))
    return out


def build_config(
    *,
    experiment_name: str,
    provider: str,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float = 0.0,
    top_p: float = 0.8,
    max_tokens: int = 16384,
    thinking_effort: Optional[str] = None,    # 'low' / 'high' / None
    per_agent_thinking: Optional[dict[str, str]] = None,
    max_rounds: int = 50,
    sample_n: int = 3,
    researcher_mode: str = "diff",
    request_timeout: int = 120,
) -> dict:
    """Build an upstream-compatible config dict.

    The upstream Pipeline reads from this and serializes to YAML itself.
    """
    # Per-agent thinking-effort maps to per-call extra_body injection (handled
    # via the patched chat method). The upstream create_llm_client will
    # forward any non-framework keys in `api` to extra_params, which the
    # OpenAI SDK will reject for unknown kwargs. We use extra_body as the
    # escape hatch so MiniMax-M3's thinking parameter is accepted.
    #
    # Per-provider thinking shapes (verified by /workspace/asi-evolve/
    # tests/manual/probe_minimax.py on the live API, 2026-09-25):
    #   - MiniMax: accepts BOTH formats:
    #     (a) {"reasoning_effort": "high"} — simple, lowercase
    #     (b) {"thinking": {"type":"enabled","effort":"high"}} — Anthropic-style
    #     (c) {"thinking": {"type":"enabled","budget_tokens": N}} — OpenAI-style
    #     Server validates budget_tokens (~500ms overhead) but ignores effort.
    #     We'll use the OpenAI-style budget: budget_tokens scales with effort
    #     (low=2048, high=8192). Falls back gracefully if budget unsupported.
    #   - Anthropic: {"thinking": {"type":"enabled","budget_tokens":N}}
    #   - OpenAI / Google / Mistral / others: thinking param is ignored, won't error
    extra_body: dict = {}
    if per_agent_thinking:
        # The chat() patch will pick the right effort per call_name and
        # rewrite the budget value. Here we just set a sane default so
        # a bare config has SOMETHING the server can gate on.
        effort = per_agent_thinking.get("default", "low")
        budget = _thinking_budget_for(effort)
        extra_body["thinking"] = {
            "type": "enabled",
            "effort": effort,        # MiniMax prefers this (sent first)
            "budget_tokens": budget, # Anthropic uses this
            "_per_agent": per_agent_thinking,
        }
    elif thinking_effort:
        budget = _thinking_budget_for(thinking_effort)
        extra_body["thinking"] = {
            "type": "enabled",
            "effort": thinking_effort,
            "budget_tokens": budget,
        }

    cfg = {
        "experiment_name": experiment_name,
        "api": {
            "provider": provider,
            "base_url": base_url,
            "api_key": api_key,
            "model": model,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            # v0.1.4: removed fixed seed=42. A hard-coded seed combined
            # with temperature=0 produced byte-identical LLM output
            # across rounds for local models (the same candidate got
            # re-generated forever, with the same score). Without the
            # seed AND with temperature=0.3 each call has fresh
            # sampling and produces a different candidate.
            #
            # v0.1.4: timeout=120 (was 300). MiniMax-M3 long-thinking
            # calls (19s in our probe) need ~60-120s. Anything longer than
            # 2 minutes is a hung socket that the wrapper should bail on.
            # The httpx client splits this into read=120, connect=5,
            # write=10, pool=10 so partial failures fail fast.
            #
            # retry_times=3 with retry_delay=5: the OpenAI SDK's internal
            # max_retries only handles 5xx + connection drops AFTER the
            # first attempt. MiniMax specifically returns 200 with empty
            # body or drops the connection mid-response, both of which
            # surface as APIConnectionError and need a fresh socket. The
            # wrapper-level retry loop with a 5s backoff gives the load
            # balancer time to route around a bad backend. Each retry
            # opens a fresh connection (max_keepalive_connections=0).
            #
            # max_retries=0: DO NOT let the OpenAI SDK retry internally.
            # The SDK's internal retry uses ITS OWN exponential backoff
            # (~2s, ~4s, ~8s...) without our per-phase httpx timeout
            # enforcement, so a stuck connection can hang for 3+ minutes
            # per internal retry → 9 minutes total per call with the
            # SDK's max_retries=2 default. Disabling it means each call
            # fails fast (per-phase httpx timeout bounds the hang) and
            # the wrapper's retry_times=3 takes over with predictable
            # 5s backoffs and fresh-TCP-per-attempt.
            "timeout": request_timeout,
            "retry_times": 3,
            "retry_delay": 5,
            "max_retries": 0,
        },
        "logging": {
            "level": "INFO",
            "console": True,
            "wandb": {"enabled": False, "offline": False, "project": "asi-evolve", "entity": ""},
        },
        "pipeline": {
            "agents": {"manager": False, "researcher": True, "engineer": True, "analyzer": True},
            "researcher": {
                "diff_based_evolution": False if researcher_mode == "full" else True,
                "diff_pattern": r"<<<<<<< SEARCH\n(.*?)=======\n(.*?)>>>>>>> REPLACE",
                "max_code_length": 10000,
            },
            "max_retries": {"researcher": 5, "engineer": 3, "analyzer": 3},
            "engineer_timeout": 1800,
            "parallel": {"num_workers": 1},
            "sample_n": sample_n,
            "judge": {"enabled": False, "ratio": 0.2},
        },
        "cognition": {
            "storage_dir": "cognition_data",
            "embedding": {"model": "sentence-transformers/all-MiniLM-L6-v2", "dimension": 384},
            "faiss": {"index_type": "IP"},
            "retrieval": {"top_k": 3, "score_threshold": 0.3},
            "web_search": {"enabled": False},
        },
        "database": {
            "storage_dir": "database_data",
            "max_size": None,
            "embedding": {"model": "sentence-transformers/all-MiniLM-L6-v2", "dimension": 384},
            "sampling": {
                "algorithm": "island",
                "ucb1_c": 1.414,
                "island": {
                    "num_islands": 5,
                    "migration_interval": 10,
                    "migration_rate": 0.1,
                    "exploration_ratio": 0.2,
                    "exploitation_ratio": 0.3,
                },
            },
            "faiss": {"index_type": "IP"},
        },
    }

    # Per-agent thinking-effort: put the extra_body in cfg["api"] so it
    # flows through to the OpenAI SDK as an extra request-body field.
    # The OpenAI SDK's `extra_body` kwarg passes through unknown keys
    # without validation, which is exactly what MiniMax-M3 needs.
    if extra_body:
        cfg["api"]["extra_body"] = extra_body

    return cfg


# ===========================================================================
# Stop conditions
# ===========================================================================

@dataclass
class StopConfig:
    """User-supplied stop conditions."""
    max_rounds: int = 50
    max_hours: float | None = None
    plateau_k: int | None = None       # stop if best hasn't improved in K rounds
    threshold: float | None = None     # stop if any candidate >= threshold


@dataclass
class StopState:
    """Internal state for the stop-condition checker."""
    best_score: float = -float("inf")
    rounds_since_improvement: int = 0
    start_time: float = field(default_factory=time.time)


def _patched_researcher_run(
    self,
    _original_run=None,
    _max_code_length=10000,
    *args,
    **kwargs,
):
    """Module-level version of the truncation-safety wrapper.

    The instance method (first arg `self`) plus _original_run + _max_code_length
    are passed positionally for testability; production callers pass kwargs
    `_original_run=` and `_max_code_length=` via the bound-method dispatcher.
    """
    result = _original_run(self, *args, **kwargs)
    code = result.get("code") or ""
    if len(code) > _max_code_length:
        code = code[:_max_code_length]
        result["code"] = code
    try:
        compile(code, "<researcher-output>", "exec")
    except SyntaxError as exc:
        logger = getattr(self, "logger", None)
        if logger:
            logger.warning(
                f"[Researcher] Generated code fails to parse "
                f"({type(exc).__name__}: {exc}). Marking round as truncated."
            )
        return {
            "name": (result.get("name") or "") + " [TRUNCATED]",
            "motivation": (
                "asi-evolve v0.1.20: upstream Researcher truncated "
                f"the generated code to {_max_code_length} chars, "
                f"cutting it mid-function (last line was: {code.splitlines()[-1][:60]!r}). "
                "The original generation exceeded the max_code_length budget. "
                "Try --researcher-mode=full or a model with larger max_tokens."
            ),
            "code": code,
            "_truncated": True,
        }
    if "def generate" not in code and "generate =" not in code:
        logger = getattr(self, "logger", None)
        if logger:
            logger.warning(
                "[Researcher] Generated code does not define `generate()`. "
                "Marking round as truncated."
            )
        return {
            "name": (result.get("name") or "") + " [NO_GENERATE]",
            "motivation": (
                "asi-evolve v0.1.20: Researcher's diff-mode output "
                "did not include a `generate()` function. Likely the "
                "SEARCH/REPLACE blocks targeted a different function "
                "or the LLM produced an incomplete edit."
            ),
            "code": code,
            "_truncated": True,
        }
    return result


def _install_researcher_truncation_safety(researcher_instance, researcher_class):
    """Replace Researcher.run on the class with a truncation-safe wrapper.

    Production: called from Runner.run() after Pipeline construction.
    Tests: called with a MagicMock + Researcher class.
    """
    original_run = researcher_class.run
    max_code_length = getattr(researcher_instance, "max_code_length", 10000)

    def bound_wrapper(self, *args, **kwargs):
        return _patched_researcher_run(
            self,
            _original_run=original_run,
            _max_code_length=max_code_length,
            *args,
            **kwargs,
        )

    researcher_class.run = bound_wrapper
    logger = getattr(researcher_instance, "logger", None)
    if logger:
        logger.info(
            "[asi-evolve] Researcher truncation-safety patch installed "
            f"(max_code_length={max_code_length})."
        )

@dataclass
@dataclass
class StopReason:
    """What triggered the stop."""
    reason: str           # "max_rounds" | "max_hours" | "plateau" | "threshold"
    detail: str           # human-readable

    def __str__(self) -> str:
        return f"{self.reason}: {self.detail}"


def check_stop(stop_cfg: StopConfig, state: StopState, current_round: int) -> Optional[StopReason]:
    """Return a StopReason if the loop should stop, else None.

    Composite semantics: first-of {plateau, threshold, max-hours, max-rounds}.
    """
    # Threshold first — most decisive
    if stop_cfg.threshold is not None and state.best_score >= stop_cfg.threshold:
        return StopReason("threshold", f"score {state.best_score:.4f} reached threshold {stop_cfg.threshold}")

    # Plateau
    if stop_cfg.plateau_k is not None and state.rounds_since_improvement >= stop_cfg.plateau_k:
        return StopReason(
            "plateau",
            f"best score {state.best_score:.4f} hasn't improved in {state.rounds_since_improvement} rounds",
        )

    # Wall-clock
    if stop_cfg.max_hours is not None:
        elapsed_h = (time.time() - state.start_time) / 3600.0
        if elapsed_h >= stop_cfg.max_hours:
            return StopReason(
                "max_hours",
                f"elapsed {elapsed_h:.2f}h >= budget {stop_cfg.max_hours}h",
            )

    # Round budget
    if current_round >= stop_cfg.max_rounds:
        return StopReason(
            "max_rounds",
            f"completed {current_round} of {stop_cfg.max_rounds} rounds",
        )

    return None


# ===========================================================================
# Eval-signal check
# ===========================================================================

@dataclass
class EvalSignalReport:
    """Result of a quick sanity check on the user's evaluator."""
    ok: bool
    constant_output: bool
    tiny_range: bool
    high_variance: bool
    all_nan: bool
    warning_message: str = ""

    def __str__(self) -> str:
        if self.ok:
            return "evaluator signal looks healthy"
        return f"WARNING: weak evaluator signal — {self.warning_message}"


def eval_signal_check(scores: list[float]) -> EvalSignalReport:
    """Inspect a handful of evaluation results and flag weak signals.

    Cheap heuristic — runs after the first 5-10 evaluations. Doesn't abort
    the run, just warns. A weak evaluator means the evolutionary loop will
    drift on noise rather than real signal.
    """
    if not scores:
        return EvalSignalReport(ok=True, constant_output=False, tiny_range=False, high_variance=False, all_nan=False)

    clean = [s for s in scores if s is not None and not (isinstance(s, float) and s != s)]
    if not clean:
        return EvalSignalReport(
            ok=False, constant_output=False, tiny_range=False,
            high_variance=False, all_nan=True,
            warning_message="evaluator returned NaN for every candidate — check eval.sh",
        )

    if len(set(clean)) == 1:
        return EvalSignalReport(
            ok=False, constant_output=True, tiny_range=True,
            high_variance=False, all_nan=False,
            warning_message=f"evaluator returned the same score ({clean[0]}) for every candidate — no signal",
        )

    rng = max(clean) - min(clean)
    if rng < 0.05:
        return EvalSignalReport(
            ok=False, constant_output=False, tiny_range=True,
            high_variance=False, all_nan=False,
            warning_message=f"score range is {rng:.4f} (<0.05) — too tight to differentiate candidates",
        )

    mean = sum(clean) / len(clean)
    var = sum((x - mean) ** 2 for x in clean) / len(clean)
    std = var ** 0.5
    if std > abs(mean):
        return EvalSignalReport(
            ok=False, constant_output=False, tiny_range=False,
            high_variance=True, all_nan=False,
            warning_message=f"score std ({std:.3f}) > mean ({mean:.3f}) — signal-to-noise is poor",
        )

    return EvalSignalReport(ok=True, constant_output=False, tiny_range=False, high_variance=False, all_nan=False)


# ===========================================================================
# The Runner
# ===========================================================================

@dataclass
class RunOptions:
    """All the knobs a user can turn when running asi-evolve."""
    # Required
    name: str
    problem: Path
    initial_program: Path
    evaluator: Path
    eval_script: Optional[Path] = None
    cognition: Optional[Path] = None
    # v0.1.11: when True, the Analyzer's natural-language summary of
    # each new node is auto-seeded into the cognition store for future
    # rounds to retrieve via FAISS. Useful with --serve because the
    # dashboard's cognition panel grows in real time as the run
    # progresses, demonstrating the loop's self-improvement.
    cognition_auto_add: bool = False

    # Provider config
    provider: str = "minimax"
    base_url: str = "https://api.minimax.io/v1"
    api_key: str = ""
    model: str = "MiniMax-M3"
    # v0.1.4: default temperature 0.3 (was 0.0). At temperature=0 small
    # local models like qwen2.5-coder:7b get stuck in local minima
    # and produce byte-identical output across rounds (the LLM
    # keeps regenerating "Priority-Aware Memory-Aware Scheduler with
    # Latency and Fairness Constraints" with score 0.1547 forever).
    # 0.3 is enough to break the determinism without making outputs
    # random. Override per-provider in build_config below.
    temperature: float = 0.3
    top_p: float = 0.8
    max_tokens: int = 16384
    thinking_effort: Optional[str] = None
    per_agent_thinking: Optional[dict[str, str]] = None

    # Loop config
    max_rounds: int = 50
    sample_n: int = 3
    max_hours: Optional[float] = None
    plateau_k: Optional[int] = None
    threshold: Optional[float] = None

    # Per-call request timeout in seconds. The httpx client uses this as
    # the read timeout (connect/write/pool each get a different fixed
    # value the SDK picks). 120s covers normal MiniMax long-thinking
    # calls (19s on our probe, 60-180s in production). Lower values fail
    # fast on hung sockets but raise to 240 if your runs genuinely
    # involve 180s+ calls.
    request_timeout: int = 120

    # Researcher mode (v0.1.4 patch)
    # diff = LLM emits <<<<<<< SEARCH / >>>>>>> REPLACE blocks applied
    #   to the parent code. Saves tokens on large files but small models
    #   (qwen2.5-coder:7b, llama-3.1-8b) often fail to produce matching
    #   search text, causing "Diff block: Search text not found in code"
    #   warnings and forcing full-rewrite retries anyway.
    # full = LLM rewrites the whole candidate from scratch. More tokens
    #   but more reliable for local 7B-8B models.
    researcher_mode: str = "diff"

    # Resilience knobs (v0.1.4)
    inter_call_delay_seconds: float = 0.0
    max_consecutive_connection_failures: int = 3

    # Output
    output_dir: Optional[Path] = None       # if None, uses default runs/<name>-<ts>/

    # Run hooks (callbacks for the dashboard or external observers)
    on_round: Optional[Callable[[int, dict], None]] = None
    on_stop: Optional[Callable[[StopReason], None]] = None


class Runner:
    """The orchestrator. Wraps the vendored Pipeline with our extras."""

    def __init__(self, options: RunOptions):
        self.opts = options
        self._stop_requested = False

    def _populate_cognition_store(self, exp_dir: Path) -> int:
        """Read the user's cognition file, chunk it, and seed the
        ``cognition_data/`` directory the framework will load from.

        Replaces the old "generate init_cognition.py + runpy in-process"
        pattern, which kept failing on Windows with SyntaxErrors and
        unicode-escape bugs from path interpolation inside the generated
        source. The real implementation talks to ``Cognition`` directly:
        instantiate, call ``.reset()`` + ``.add()`` + ``._save()``.

        Returns the number of items added.
        """
        if self.opts.cognition is None or not self.opts.cognition.exists():
            return 0
        from asi_evolve._vendor.ASI_Evolve.cognition.cognition import Cognition
        from asi_evolve._vendor.ASI_Evolve.utils.structures import CognitionItem

        text = Path(self.opts.cognition).read_text(encoding="utf-8")
        chunks = _chunk_cognition_text(text, source_name=self.opts.cognition.stem)

        cog = Cognition(storage_dir=exp_dir / "cognition_data")
        cog.reset()
        for i, (title, body) in enumerate(chunks):
            cog.add(CognitionItem(
                content=body,
                source=self.opts.cognition.stem,
                metadata={"chunk_index": i, "title": title},
            ))
        cog._save()
        return len(chunks)

    def _persist_round_stats(self, exp_dir: Path, rounds_done: int) -> None:
        """Snapshot the current run state to run_stats.json after each round.

        Schema (one entry per round, accumulated over time):
            {
              "run_id": str,
              "name": str,
              "provider": str,
              "model": str,
              "started_at": iso_timestamp,
              "last_updated": iso_timestamp,
              "rounds": [
                {
                  "round": int,
                  "score": float | None,
                  "node_name": str,
                  "motivation": str,
                  "timestamp": iso,
                  "is_best": bool,
                },
                ...
              ],
              "best": {
                "node_id": int,
                "score": float | None,
                "name": str,
                "motivation": str,
              },
              "stop_reason": str | None,
              "complete": bool,
            }

        The dashboard's /status, /best, /history endpoints read from this file
        when present (rather than re-scanning step_N/results.json), making
        the dashboard view stable across restarts.
        """
        import time as _time
        stats_file = exp_dir / "run_stats.json"

        # Load existing stats (if any) so we accumulate
        if stats_file.exists():
            try:
                stats = json.loads(stats_file.read_text(encoding="utf-8"))
            except Exception:
                stats = {}
        else:
            stats = {}

        # Top-level fields
        stats.setdefault("run_id", self.opts.name)
        stats["name"] = self.opts.name
        stats["provider"] = self.opts.provider
        stats["model"] = self.opts.model
        stats.setdefault("started_at", _time.strftime("%Y-%m-%dT%H:%M:%S"))
        stats["last_updated"] = _time.strftime("%Y-%m-%dT%H:%M:%S")
        stats.setdefault("complete", False)
        stats.setdefault("stop_reason", None)

        # Build the round entry from the latest node + matching step
        try:
            pipeline = getattr(self, "_pipeline", None)
            if pipeline is None:
                return
            db_obj = getattr(pipeline, "database", None)
            if db_obj is None:
                return
            all_nodes = db_obj.get_all() if hasattr(db_obj, "get_all") else list(db_obj)
            if not all_nodes:
                return
            # v0.1.18: when persisting round 0, pick the LOWEST-id node (the
            # initial node). For rounds > 0, pick the highest-id (the
            # just-added one). This way each round entry corresponds to
            # the correct node.
            if rounds_done == 0:
                latest = min(all_nodes, key=lambda n: getattr(n, "id", 0) or 0)
            else:
                latest = max(all_nodes, key=lambda n: getattr(n, "id", 0) or 0)
            score = (getattr(latest, "results", {}) or {}).get("score") if isinstance(getattr(latest, "results", None), dict) else None
            motivation = getattr(latest, "motivation", "") or ""
            name = getattr(latest, "name", "") or f"node_{rounds_done}"
            timestamp = getattr(latest, "created_at", None) or _time.strftime("%Y-%m-%dT%H:%M:%S")
            latest_id = getattr(latest, "id", rounds_done)

            # v0.1.18: Prefer step_N/code from disk (the actual code the
            # Engineer evaluated). Upstream's nodes.json[id].code sometimes
            # stores the unmodified baseline (when the diff-mode Researcher's
            # fallback returns base_code on diff-apply failure), but the
            # disk file always reflects what was actually evaluated.
            step_dir = exp_dir / "steps" / f"step_{latest_id}"
            code_path = step_dir / "code"
            code = ""
            if code_path.exists():
                try:
                    code = code_path.read_text(encoding="utf-8")
                except Exception:
                    pass
            # Fallback: node-object code (rare)
            if not code:
                code = getattr(latest, "code", "") or ""
            results_path = step_dir / "results.json"
            step_meta = {}
            if results_path.exists():
                try:
                    step_meta = json.loads(results_path.read_text(encoding="utf-8"))
                except Exception:
                    pass
        except Exception:
            return

        # Append or replace this round's entry
        rounds = stats.get("rounds", [])
        # Remove any prior entry for the same round number (so re-persists
        # don't accumulate duplicates after a re-run)
        rounds = [r for r in rounds if r.get("round") != rounds_done]
        rounds.append({
            "round": rounds_done,
            "score": score,
            "node_id": latest_id,
            "node_name": name,
            "motivation": (motivation or "")[:400],
            "code": code,
            "timestamp": timestamp,
            "step_metadata": step_meta,
        })
        # Sort by round number ascending
        rounds.sort(key=lambda r: r.get("round", 0))
        stats["rounds"] = rounds

        # Best snapshot: highest-scoring non-null entry
        scored = [r for r in rounds if r.get("score") is not None]
        if scored:
            best_round = max(scored, key=lambda r: r["score"])
            stats["best"] = {
                "node_id": best_round.get("node_id"),
                "score": best_round.get("score"),
                "name": best_round.get("node_name", ""),
                "motivation": best_round.get("motivation", ""),
                "round": best_round.get("round"),
                "code": best_round.get("code", ""),
            }
            # Mark each round with is_best
            best_id = best_round.get("node_id")
            for r in rounds:
                r["is_best"] = r.get("node_id") == best_id

        # Atomic write
        stats_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = stats_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(stats_file)

    def _mark_run_complete(self, exp_dir: Path, stop_kind: str) -> None:
        """Mark run_stats.json as complete + record the stop reason.

        Called once when the run finishes (any reason). Doesn't touch rounds —
        those were already persisted per-round. Just flips complete=True and
        records the stop kind so the dashboard's status panel can show
        "complete (max_rounds)" after restart.
        """
        import time as _time
        stats_file = exp_dir / "run_stats.json"
        if not stats_file.exists():
            return
        try:
            stats = json.loads(stats_file.read_text(encoding="utf-8"))
        except Exception:
            return
        stats["complete"] = True
        stats["stop_reason"] = stop_kind
        stats["last_updated"] = _time.strftime("%Y-%m-%dT%H:%M:%S")
        tmp = stats_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(stats_file)

    def request_stop(self) -> None:
        """Set the soft-stop flag. The current round will finish, then the loop exits."""
        self._stop_requested = True
        # Also flip the per-LLMClient flag so any in-flight chat() retry loop
        # bails out at the top of its next iteration. This makes Ctrl-C
        # actually interrupt a blocking httpx call on Windows + Git Bash,
        # where the C-level syscall can hold Python's signal handler hostage.
        if hasattr(self, "_llm_client") and self._llm_client is not None:
            self._llm_client._stop_requested = True

    def run_with_interrupt(self) -> StopReason:
        """Run with Windows-safe Ctrl-C handling.

        Wraps `self.run()` in a daemon worker thread + main-thread signal
        polling. On Windows + Git Bash, signal.signal() registers the
        handler but Python can't deliver SIGINT while the main thread is
        blocked inside a C-level syscall (e.g. an httpx socket read).
        Running the loop in a daemon thread lets the main thread receive
        the signal, set the stop flag, and (on second Ctrl-C) call
        os._exit(130) to force-terminate the process — the daemon
        thread is killed automatically when the interpreter exits.

        Returns whatever `self.run()` returns. Same StopReason types.
        """
        original_handler = signal.getsignal(signal.SIGINT)
        result_box: List[StopReason] = []
        exception_box: List[BaseException] = []
        done = threading.Event()
        sigint_count = [0]

        def _worker():
            try:
                result_box.append(self.run())
            except BaseException as e:
                exception_box.append(e)
            finally:
                done.set()

        def _on_sigint(sig, frame):
            sigint_count[0] += 1
            self.request_stop()
            if sigint_count[0] == 1:
                print(
                    "\n[asi-evolve] Ctrl-C received — finishing current step "
                    "and stopping cleanly. Press Ctrl-C again to force quit.",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                print(
                    "\n[asi-evolve] Second Ctrl-C — force quit (exit 130).",
                    file=sys.stderr,
                    flush=True,
                )
                # daemon=True means the interpreter exit kills the worker
                # thread with it. os._exit bypasses all Python-level cleanup
                # (atexit, finally blocks) but is the only reliable way out
                # of a blocked C-level syscall on Windows.
                os._exit(130)

        thread = threading.Thread(target=_worker, daemon=True)
        signal.signal(signal.SIGINT, _on_sigint)
        thread.start()
        try:
            # Poll instead of thread.join() — join() can also swallow the
            # second SIGINT while blocked on Windows.
            while not done.wait(timeout=0.2):
                pass
        finally:
            signal.signal(signal.SIGINT, original_handler)

        if exception_box:
            raise exception_box[0]
        return result_box[0] if result_box else StopReason("user_request", "interrupted before result")

    def run(self) -> StopReason:
        """Execute the full loop. Returns a StopReason describing why it stopped."""
        # Dashboard reads these via the Flask server's status endpoint.
        # Initialize early so /api/run/<id>/status returns useful numbers
        # even when the page loads between rounds.
        self._start_time = time.time()
        self._last_score = None
        self._last_best_score = None
        self._stop_reason = None

        # 1. Resolve provider config
        detected = detect_provider(self.opts.base_url)
        if detected != self.opts.provider and self.opts.provider == "minimax":
            # Trust the user's provider hint; just warn
            pass
        pc = provider_config(detected, self.opts.base_url)

        # 2. Resolve output dir
        if self.opts.output_dir is None:
            ts = time.strftime("%Y%m%d-%H%M%S")
            self.opts.output_dir = Path("runs") / f"{self.opts.name}-{ts}"
        self.opts.output_dir.mkdir(parents=True, exist_ok=True)

        # 3. Build experiment folder under output_dir
        exp_dir = build_experiment_folder(
            name=self.opts.name,
            base_dir=self.opts.output_dir,
            problem=self.opts.problem,
            initial_program=self.opts.initial_program,
            evaluator=self.opts.evaluator,
            cognition=self.opts.cognition,
            eval_script=self.opts.eval_script,
        )

        # 3b. init_cognition.py is run AFTER Pipeline() is constructed,
        # see step 7-alt below — Pipeline.__init__ initializes the Cognition
        # FAISS index from disk, so we must populate + reload AFTER, not before.

        # 4. Resolve eval_script to absolute path. The upstream Engineer's
        # `bash <eval_script>` is invoked from a per-step cwd, so relative
        # paths break. Resolve once here so the path is always valid.
        if self.opts.eval_script is not None:
            abs_eval_script = Path(self.opts.eval_script).resolve()
            if not abs_eval_script.exists():
                raise FileNotFoundError(
                    f"asi-evolve: eval script not found: {abs_eval_script}"
                )
        else:
            abs_eval_script = None

        # 4. Build config + write to experiment dir
        config = build_config(
            experiment_name=self.opts.name,
            provider=self.opts.provider,
            base_url=self.opts.base_url,
            api_key=self.opts.api_key,
            model=self.opts.model,
            temperature=self.opts.temperature,
            top_p=self.opts.top_p,
            max_tokens=self.opts.max_tokens,
            thinking_effort=self.opts.thinking_effort,
            per_agent_thinking=self.opts.per_agent_thinking,
            max_rounds=self.opts.max_rounds,
            sample_n=self.opts.sample_n,
            researcher_mode=self.opts.researcher_mode,
            # v0.1.4: per-provider default request timeout. The user can
            # override via --request-timeout=N. Local-model servers get 60s
            # (fail fast), MiniMax gets 240s (long-thinking headroom),
            # Anthropic gets 600s (SDK caps 10min non-streaming).
            request_timeout=self.opts.request_timeout or pc.default_request_timeout,
        )

        # The vendored Pipeline reads its config from the experiment dir.
        # We write our config.yaml there and point Pipeline at it.
        config_path = exp_dir / "config.yaml"
        import yaml
        config_path.write_text(yaml.dump(config, default_flow_style=False, sort_keys=False))

        # 5. Build a LLM-content post-processor hook (for MiniMax think blocks)
        _install_content_preprocessor(detected, self.opts.per_agent_thinking)

        # 6. The vendored Pipeline hardcodes `base_dir = Path(__file__).parent.parent / "experiments"`,
        #    so it looks for the experiment folder inside the vendored tree. We override
        #    the base_dir via a class-level attribute so the Pipeline writes directly to
        #    our output directory — no symlink hack, no writes to the installed package.
        from asi_evolve._vendor.ASI_Evolve.pipeline import Pipeline as _Pipeline
        _Pipeline._asi_evolve_override_base_dir = str(exp_dir.parent.resolve())

        # 7. Populate the cognition store BEFORE Pipeline construction.
        # Pipeline.__init__ instantiates Cognition() which calls _load()
        # once on disk state — so we write the JSON + FAISS files first,
        # then Pipeline picks them up. No stub script, no runpy, no
        # in-process execution; the wrapper talks to Cognition() the
        # same way the framework does.
        cognition_count = 0
        if self.opts.cognition is not None and self.opts.cognition.exists():
            try:
                cognition_count = self._populate_cognition_store(exp_dir)
                if cognition_count:
                    print(
                        f"[asi-evolve] cognition: populated {cognition_count} items "
                        f"from {self.opts.cognition.name}",
                        file=sys.stderr, flush=True,
                    )
            except Exception as e:
                print(
                    f"[asi-evolve] WARN: cognition population failed: {type(e).__name__}: {e}",
                    file=sys.stderr, flush=True,
                )

        # 7a. Construct the vendored Pipeline (lazy import — heavy deps)
        pipeline = _Pipeline(
            config_path=str(config_path),
            experiment_name=self.opts.name,
        )

        # 7b. Patch Pipeline.run_step so cognition retrieval never returns 0
        # for legitimate queries. The upstream loop searches with
        # `node.analysis or node.motivation` and applies score_threshold=0.3
        # — both can drop to 0 items per round. Wrap search() with
        # fallbacks: (1) no-threshold same-query, (2) problem-text, (3)
        # generic keywords. The store itself is already populated above.
        problem_text = ""
        try:
            problem_md = exp_dir / "input.md"
            if problem_md.exists():
                problem_text = problem_md.read_text(encoding="utf-8")[:500]
        except Exception:
            problem_text = ""

        original_run_step = pipeline.run_step

        def patched_run_step(*args, **kwargs):
            original_search = pipeline.cognition.search

            def search_with_fallback(query, top_k=None):
                items = original_search(query, top_k)
                if items:
                    return items
                try:
                    items = pipeline.cognition.retrieve(
                        query, top_k=top_k, score_threshold=None
                    )
                except Exception:
                    items = []
                if items:
                    return items
                for fallback in (problem_text, "scheduler memory latency priority budget"):
                    if not fallback or not fallback.strip():
                        continue
                    items = original_search(fallback, top_k=top_k)
                    if items:
                        return items
                return []

            pipeline.cognition.search = search_with_fallback
            try:
                return original_run_step(*args, **kwargs)
            finally:
                pipeline.cognition.search = original_search

        pipeline.run_step = patched_run_step

        # 7c. Apply v0.1.4 resilience knobs to the pipeline's shared LLMClient.
        # All agents (researcher, manager, engineer, analyzer) share the same
        # `pipeline.llm` instance, so one config wiring covers every call.
        from asi_evolve._vendor.ASI_Evolve.utils.llm import CircuitBreakerTripped
        max_failures = self.opts.max_consecutive_connection_failures
        if hasattr(pipeline, "llm"):
            pipeline.llm.inter_call_delay_seconds = (
                self.opts.inter_call_delay_seconds
            )
            pipeline.llm.consecutive_connection_failures = 0
            # Wire the runner's _stop_requested flag onto the LLMClient so the
            # chat() retry loop can bail out on Ctrl-C even when a single
            # httpx call is blocked at the C level (Windows + Git Bash).
            pipeline.llm._stop_requested = False
            self._llm_client = pipeline.llm  # keep a ref so request_stop() can flip it
            self._pipeline = pipeline  # v0.1.17: stats persistence needs the pipeline ref

            def _on_connection_failure(count: int, error: BaseException):
                if count >= max_failures:
                    self.request_stop()
                    # Also set the per-LLMClient flag so the very next chat()
                    # call raises CircuitBreakerTripped instead of going through
                    # all 9 minutes of retries on a dead network.
                    pipeline.llm._circuit_breaker_tripped = True
                    print(
                        f"[asi-evolve] circuit breaker tripped: "
                        f"{count} consecutive connection failures "
                        f"(threshold {max_failures}). Requesting stop. "
                        f"Last error: {type(error).__name__}: {error}",
                        file=sys.stderr,
                        flush=True,
                    )

            pipeline.llm.connection_failure_handler = _on_connection_failure

        # 7d. v0.1.20: Truncation safety for the upstream Researcher.
        # See _patched_researcher_run for details. Installed via the module-level
        # helper so it's importable from tests.
        try:
            from asi_evolve._vendor.ASI_Evolve.pipeline.researcher.researcher import (
                Researcher as _Researcher,
            )
            _install_researcher_truncation_safety(
                pipeline.researcher, _Researcher,
            )
        except Exception as patch_exc:
            print(
                f"[asi-evolve] WARN: truncation-safety patch install failed: "
                f"{type(patch_exc).__name__}: {patch_exc}",
                file=sys.stderr, flush=True,
            )

        # 7b. Stop-condition state
        stop_cfg = StopConfig(
            max_rounds=self.opts.max_rounds,
            max_hours=self.opts.max_hours,
            plateau_k=self.opts.plateau_k,
            threshold=self.opts.threshold,
        )
        state = StopState()

        # Cache the LLMClient reference for the loop below.
        pipeline_llm = getattr(pipeline, "llm", None)

        # 8. Signal handling is installed by run_with_interrupt() at the
        # CLI entry point — it runs this method in a daemon thread and
        # installs the SIGINT handler on the main thread. We CANNOT call
        # signal.signal() here because we're not always running on the
        # main thread (when called via run_with_interrupt), and Python
        # raises ValueError("signal only works in main thread") if a
        # non-main thread tries to install a signal handler. Callers
        # that invoke runner.run() directly (without run_with_interrupt)
        # get the default SIGINT behavior (KeyboardInterrupt on the next
        # bytecode boundary, which won't interrupt blocked C-level
        # syscalls — but that's their problem).
        # 9. Run the loop one round at a time so we can check stop conditions
        # between rounds (and react to soft-stops / circuit-breaker).
        # Upstream's Pipeline.run() takes max_steps — we pass 1 and loop.
        rounds_done = 0

        # v0.1.18: ensure round 0 (initial node) is persisted to run_stats.json.
        # The vendored Pipeline creates the initial node inside its first
        # pipeline.run() call, NOT in the constructor. So we can't persist
        # round 0 here (db is still empty). Instead, persist it after the
        # first pipeline.run() — by then the initial node is in the db, and
        # the round-1 node is also there, so we use the lowest-id node as
        # the round-0 entry.
        # NOTE: the actual call is hoisted into the loop body (after
        # pipeline.run completes on the first iteration).

        while rounds_done < self.opts.max_rounds:
            if self._stop_requested:
                sr = StopReason("user_request", "user requested stop (SIGINT)")
                self._stop_reason = sr
                return sr

            # Track whether this round actually produced a successful step.
            # The Pipeline doesn't raise on step failures (it logs "Step
            # failed, continuing"), so we compare pipeline.step counts.
            step_before = getattr(pipeline, "step", 0)
            try:
                pipeline.run(
                    max_steps=1,
                    eval_script=str(abs_eval_script or (exp_dir / "eval.sh")),
                    sample_n=self.opts.sample_n,
                )
            except CircuitBreakerTripped as cb_exc:
                # Connection-failure circuit breaker tripped — exit
                # immediately with a clean StopReason instead of waiting
                # for the loop boundary.
                sr = StopReason(
                    "connection_failures",
                    str(cb_exc),
                )
                self._stop_reason = sr
                return sr
            except Exception as step_exc:
                print(
                    f"[asi-evolve] step {step_before + 1} raised: "
                    f"{type(step_exc).__name__}: {step_exc}",
                    file=sys.stderr,
                    flush=True,
                )

            step_after = getattr(pipeline, "step", step_before)
            if step_after > step_before:
                rounds_done += 1

                # v0.1.18: persist round 0 the first time we observe a new
                # node. The initial node was created inside pipeline.run()
                # (NOT in the Pipeline constructor), so it's only in the
                # database now. We persist the lowest-id node as round 0
                # explicitly — without this, the dashboard's History panel
                # starts at round 1.
                if rounds_done == 1:
                    try:
                        self._persist_round_stats(exp_dir, rounds_done=0)
                    except Exception as persist_exc:
                        print(
                            f"[asi-evolve] WARN: round-0 stats persistence failed: "
                            f"{type(persist_exc).__name__}: {persist_exc}",
                            file=sys.stderr,
                            flush=True,
                        )

                # v0.1.17: persist per-round snapshot to disk so the dashboard
                # can show the same view across restarts. Without this, the
                # user's per-round history disappears the moment they Ctrl-C
                # out of the dashboard. run_stats.json accumulates round
                # snapshots and is appended-to (not overwritten) so partial
                # state from interrupted runs is preserved.
                try:
                    self._persist_round_stats(exp_dir, rounds_done)
                except Exception as persist_exc:
                    # Persistence is best-effort; never break the run loop
                    print(
                        f"[asi-evolve] WARN: stats persistence failed: "
                        f"{type(persist_exc).__name__}: {persist_exc}",
                        file=sys.stderr,
                        flush=True,
                    )

                # Auto-add: when enabled, take the analyzer's insight on the
                # new node and seed it into the cognition store for future
                # rounds. The Researcher in subsequent rounds will then see
                # it via FAISS retrieval just like the user-supplied items.
                #
                # Source of truth: the latest node's analyzer-written
                # `analysis` field (natural-language summary), with
                # `motivation` as fallback. We don't auto-add the code itself
                # — that's already in the database; cognition is for
                # human-readable insights.
                if self.opts.cognition_auto_add:
                    try:
                        latest = _latest_node_summary(pipeline)
                        # v0.1.11 patch: log when helper returns None so the
                        # user can tell apart "no analysis text" from "auto-add
                        # silently broken". Print only on the empty path; the
                        # successful path is logged by the add() call below.
                        if not latest:
                            nodes = pipeline.database.get_all() if hasattr(pipeline, "database") else []
                            print(
                                f"[asi-evolve] cognition: round {rounds_done} "
                                f"skipped auto-add (no analysis/motivation on "
                                f"latest of {len(nodes)} nodes)",
                                file=sys.stderr,
                                flush=True,
                            )
                        if latest:
                            _append_cognition_item(
                                storage_dir=exp_dir / "cognition_data",
                                content=latest["content"],
                                title=f"Round {rounds_done} insight",
                                node_name=latest.get("name", ""),
                                score=latest.get("score"),
                            )
                            print(
                                f"[asi-evolve] cognition: auto-added round {rounds_done} "
                                f"insight ({latest.get('name', 'node')}@{latest.get('score')})",
                                file=sys.stderr,
                                flush=True,
                            )
                    except Exception as cog_exc:
                        # Auto-add is best-effort. A failure here must NOT
                        # break the run loop — that's the user's whole point
                        # in enabling it (incremental benefit, not a contract).
                        print(
                            f"[asi-evolve] WARN: cognition auto-add failed: "
                            f"{type(cog_exc).__name__}: {cog_exc}",
                            file=sys.stderr,
                            flush=True,
                        )

            # Check the connection-failure circuit breaker FIRST — it can
            # fire mid-run via the LLMClient's failure handler.
            if (
                pipeline_llm is not None
                and pipeline_llm.consecutive_connection_failures >= max_failures
            ):
                sr = StopReason(
                    "connection_failures",
                    f"{max_failures} consecutive API connection failures",
                )
                self._stop_reason = sr
                return sr

            # Update stop state
            best = pipeline.get_best_node()
            if best is not None:
                new_best = best.score
                # v0.1.4 patch: a new node whose eval crashed (score=0.0
                # and an error string in results.temp.error) does NOT count
                # as a meaningful "no improvement" — the LLM didn't try
                # to produce a worse solution, it produced broken code.
                # Don't tick the plateau for that. The broken candidate
                # still gets added to the DB so future context sampling
                # learns to avoid it (the LLM will see the error trace
                # in its analyzer output), but the run budget isn't wasted
                # by a single eval-script bug.
                last_node_failed = (
                    new_best == 0.0
                    and step_after > step_before
                    and _node_eval_failed(pipeline)
                )
                if last_node_failed:
                    print(
                        f"[asi-evolve] round {rounds_done} eval crashed "
                        f"(score=0.0 + error in results); not ticking plateau",
                        file=sys.stderr,
                        flush=True,
                    )
                elif new_best > state.best_score:
                    state.best_score = new_best
                    state.rounds_since_improvement = 0

                # Update dashboard-visible fields
                self._last_best_score = state.best_score
                if new_best is not None:
                    self._last_score = new_best
                else:
                    # v0.1.4: a step that didn't improve the best also
                    # counts as a plateau tick — including steps that
                    # raised and steps where pipeline.step didn't advance.
                    state.rounds_since_improvement += 1

                # v0.1.4 patch: detect when the LLM keeps producing the
                # byte-identical candidate. Small local models at low
                # temperature get stuck in a local minimum and re-emit
                # the same code round after round, which the user can't
                # tell from the score alone (score is identical, name is
                # identical, only the underlying code is the same).
                # Surface this so the user knows what's happening.
                if step_after > step_before:
                    _print_duplicate_warning(pipeline, rounds_done)

            # v0.1.4: also tick the plateau on round_failed steps where
            # the pipeline didn't even produce a node.
            if step_after == step_before:
                state.rounds_since_improvement += 1

            if self.opts.on_round:
                self.opts.on_round(rounds_done, {
                    "best": state.best_score,
                    "rounds_since_improvement": state.rounds_since_improvement,
                    "consecutive_connection_failures": (
                        pipeline_llm.consecutive_connection_failures
                        if pipeline_llm is not None
                        else 0
                    ),
                })

            stop_reason = check_stop(stop_cfg, state, rounds_done)
            if stop_reason is not None:
                if self.opts.on_stop:
                    self.opts.on_stop(stop_reason)
                self._stop_reason = stop_reason
                # v0.1.17: persist final-state snapshot so the dashboard
                # can show the dashboard with stable state after the run
                # completes (and the user restarts the dashboard later).
                try:
                    self._mark_run_complete(exp_dir, stop_reason.reason)
                except Exception:
                    pass
                return stop_reason

        final = StopReason("max_rounds", f"completed {rounds_done} rounds")
        self._stop_reason = final
        try:
            self._mark_run_complete(exp_dir, final.reason)
        except Exception:
            pass
        return final
        # No finally needed — signal handler is owned by run_with_interrupt()


# ===========================================================================
# Content preprocessor hook
# ===========================================================================

_PREPROCESSOR_INSTALLED = False


def _node_eval_failed(pipeline) -> bool:
    """Return True if the most recently added node's eval failed.

    A node "failed eval" when its score is 0.0 AND its results dict
    contains an error string in results.temp.error — indicating the
    candidate code raised an exception when run by eval.sh (e.g. a
    NameError). The Node is still added to the DB but its score is
    meaningless, so the wrapper doesn't penalize it as a "no
    improvement" event for plateau tracking.
    """
    try:
        db = getattr(pipeline, "database", None)
        if db is None:
            return False
        all_nodes = db.get_all() if hasattr(db, "get_all") else list(db)
        if not all_nodes:
            return False
        # The last-added node is what we care about
        latest = max(all_nodes, key=lambda n: getattr(n, "id", 0) or 0)
        results = getattr(latest, "results", {}) or {}
        temp = results.get("temp", {}) if isinstance(results, dict) else {}
        return bool(temp.get("error"))
    except Exception:
        return False


def _latest_node_summary(pipeline) -> dict | None:
    """Pull a short, human-readable summary of the latest node.

    Used by the auto-add cognition hook to decide what insight (if any)
    to seed into the FAISS-backed store between rounds.

    Returns a dict with `content`, `name`, `score`, or None if the
    pipeline has no completed node yet (e.g. on round 0). Skips nodes
    whose eval crashed — those have no useful insight, just a
    traceback — to keep the cognition store signal-rich.
    """
    try:
        db = getattr(pipeline, "database", None)
        if db is None:
            return None
        all_nodes = db.get_all() if hasattr(db, "get_all") else list(db)
        if not all_nodes:
            return None
        latest = max(all_nodes, key=lambda n: getattr(n, "id", 0) or 0)
        analysis = (getattr(latest, "analysis", "") or "").strip()
        motivation = (getattr(latest, "motivation", "") or "").strip()
        results = getattr(latest, "results", {}) or {}
        score = results.get("score") if isinstance(results, dict) else None
        # Don't pollute the store with crash tracebacks
        temp = results.get("temp", {}) if isinstance(results, dict) else {}
        if temp.get("error"):
            return None
        content = analysis or motivation
        if not content:
            return None
        return {
            "content": content,
            "name": getattr(latest, "name", "") or "",
            "score": score,
        }
    except Exception:
        return None


def _append_cognition_item(
    storage_dir: Path,
    content: str,
    title: str,
    node_name: str = "",
    score: float | None = None,
) -> None:
    """Append a new item directly to the on-disk cognition.json file.

    Why not use Cognition.add()? That path:
      1. Re-instantiates EmbeddingService (sentence-transformers load),
         which is slow and prints 'Loading weights: 100%' on every round.
      2. Re-builds the FAISS index from disk in addition to in-memory.
      3. Has a hard dependency on torch/numpy even when the user just
         wants to grow a list of human-readable insights.

    The dashboard only renders items from cognition.json (not the FAISS
    index) — see serve.py /api/run/<id>/cognition endpoint. So we just
    need the JSON file to grow. The FAISS index is only consulted by
    the Researcher for retrieval, and missing-from-FAISS items still
    appear via direct-match fallback in Cognition.search().

    Format matches what Cognition._save() writes:
      {
        "items": { "<uuid>": { id, content, source, metadata } },
        "str_to_int": { "<uuid>": <int>, ... },
        "int_to_str": { "<int>": "<uuid>", ... },
        "next_int_id": <int>
      }
    """
    storage_dir = Path(storage_dir)
    storage_dir.mkdir(parents=True, exist_ok=True)
    data_file = storage_dir / "cognition.json"

    # Load existing state (if any)
    if data_file.exists():
        try:
            data = json.loads(data_file.read_text(encoding="utf-8"))
        except Exception:
            data = {"items": {}, "str_to_int": {}, "int_to_str": {}, "next_int_id": 0}
    else:
        data = {"items": {}, "str_to_int": {}, "int_to_str": {}, "next_int_id": 0}

    # Ensure all keys exist (in case the file was partial)
    data.setdefault("items", {})
    data.setdefault("str_to_int", {})
    data.setdefault("int_to_str", {})
    data.setdefault("next_int_id", 0)

    # Allocate a new UUID and int id
    new_str_id = str(uuid.uuid4())
    new_int_id = int(data["next_int_id"])
    data["next_int_id"] = new_int_id + 1

    # Write the item with the same shape Cognition.add() would produce
    data["items"][new_str_id] = {
        "id": new_str_id,
        "content": content,
        "source": "auto/Analyzer",
        "metadata": {
            "chunk_index": new_int_id,
            "title": title,
            "node_name": node_name,
            "score": score,
        },
    }
    data["str_to_int"][new_str_id] = new_int_id
    data["int_to_str"][str(new_int_id)] = new_str_id

    # Atomic write: temp file + rename to avoid torn writes if the
    # process is killed mid-flush. Critical for Windows where atomic
    # rename is reliable but partial writes aren't.
    tmp = data_file.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(data_file)


def _print_duplicate_warning(pipeline, current_round: int) -> None:
    """Detect if the latest node is byte-identical to a previous node.

    Small local models at low temperature get stuck in a local minimum
    and re-emit the same code round after round. The score stays flat
    because it's the same code evaluated the same way. The user can't
    tell from the score alone — only the underlying source files look
    identical. Surface a clear warning so the user can either raise
    --temperature or change providers.
    """
    try:
        db = getattr(pipeline, "database", None)
        if db is None:
            return
        all_nodes = db.get_all() if hasattr(db, "get_all") else list(db)
        if len(all_nodes) < 2:
            return
        # Sort by id so the latest is last
        all_nodes = sorted(all_nodes, key=lambda n: getattr(n, "id", 0) or 0)
        latest = all_nodes[-1]
        latest_code = (getattr(latest, "code", "") or "").strip()
        if not latest_code:
            return

        # Find prior nodes with byte-identical code
        dupes = []
        for prior in all_nodes[:-1]:
            prior_code = (getattr(prior, "code", "") or "").strip()
            if prior_code and prior_code == latest_code:
                dupes.append(prior)
        if not dupes:
            return

        # Get the names so the user can recognize them
        prior_names = [n.name for n in dupes[-3:]]  # show last 3
        suffix = (
            f" (same as prior rounds: {', '.join(prior_names)})"
            if prior_names
            else ""
        )
        print(
            f"[asi-evolve] round {current_round}: LLM produced a "
            f"byte-identical candidate ({len(dupes)} prior copies in DB)"
            f"{suffix}. "
            f"Try --temperature=0.7 or a stronger model.",
            file=sys.stderr,
            flush=True,
        )
    except Exception:
        # Detection is best-effort — never crash the run for a warning
        pass




def _install_content_preprocessor(provider_family: str, per_agent_thinking=None) -> None:
    """Patch the vendored LLMClient.chat() to:

    1. Strip <think> blocks before parsing (MiniMax-M3 prepends them).
    2. Inject per-agent thinking effort via extra_body based on call_name
       (researcher/manager get high, engineer/analyzer get low by default).
    """
    global _PREPROCESSOR_INSTALLED
    if _PREPROCESSOR_INSTALLED:
        return

    from asi_evolve._vendor.ASI_Evolve.utils.llm import LLMClient

    original_chat = LLMClient.chat

    def patched_chat(self, *args, **kwargs):
        # Resolve per-agent thinking effort based on call_name
        if per_agent_thinking:
            call_name = kwargs.get("call_name", "")
            role = None
            if "researcher" in call_name:
                role = "researcher"
            elif "manager" in call_name:
                role = "manager"
            elif "engineer" in call_name:
                role = "engineer"
            elif "analyzer" in call_name:
                role = "analyzer"

            if role and role in per_agent_thinking:
                effort = per_agent_thinking[role]
                budget = _thinking_budget_for(effort)
                eb = dict(kwargs.get("extra_body") or {})
                eb["thinking"] = {
                    "type": "enabled",
                    "effort": effort,
                    "budget_tokens": budget,
                }
                kwargs["extra_body"] = eb

        response = original_chat(self, *args, **kwargs)
        if response is None:
            return response
        # Strip think blocks from the content
        if hasattr(response, "content") and response.content:
            response.content = preprocess_response(response.content, provider_family)
        return response

    LLMClient.chat = patched_chat
    _PREPROCESSOR_INSTALLED = True
