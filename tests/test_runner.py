"""Tests for asi_evolve.runner — pure-data components (no LLM calls).

These tests validate the supporting functions: build_experiment_folder, build_config,
stop conditions, eval-signal check. The actual LLM-mediated flow is exercised by
the e2e smoke test in scripts/smoke_test.sh.
"""
from pathlib import Path
import time

import pytest

from asi_evolve.runner import (
    build_experiment_folder,
    build_config,
    StopConfig,
    StopState,
    StopReason,
    check_stop,
    eval_signal_check,
    EvalSignalReport,
)


# --- build_experiment_folder ---

class TestBuildExperimentFolder:
    def _make_demo_files(self, tmp_path: Path) -> dict:
        """Create a minimal experiment setup in tmp_path."""
        problem = tmp_path / "problem.md"
        problem.write_text("# Test problem")
        initial = tmp_path / "initial.py"
        initial.write_text("def construct():\n    return 0\n")
        evaluator = tmp_path / "evaluator.py"
        evaluator.write_text("def evaluate(path, out):\n    return 0\n")
        cognition = tmp_path / "cognition.py"
        cognition.write_text("# Cognition script\n")
        eval_script = tmp_path / "eval.sh"
        eval_script.write_text("#!/bin/bash\necho OK\n")
        return {
            "problem": problem, "initial": initial,
            "evaluator": evaluator, "cognition": cognition,
            "eval_script": eval_script,
        }

    def test_creates_required_files(self, tmp_path):
        src = self._make_demo_files(tmp_path)
        exp_dir = build_experiment_folder(
            name="t",
            base_dir=tmp_path,
            problem=src["problem"],
            initial_program=src["initial"],
            evaluator=src["evaluator"],
            cognition=src["cognition"],
            eval_script=src["eval_script"],
        )
        assert exp_dir.exists()
        assert (exp_dir / "input.md").exists()
        assert (exp_dir / "initial_program").exists()
        assert (exp_dir / "evaluator.py").exists()
        assert (exp_dir / "init_cognition.py").exists()
        assert (exp_dir / "eval.sh").exists()
        assert (exp_dir / "steps").exists()

    def test_eval_sh_is_executable(self, tmp_path):
        src = self._make_demo_files(tmp_path)
        exp_dir = build_experiment_folder(
            name="t",
            base_dir=tmp_path,
            problem=src["problem"],
            initial_program=src["initial"],
            evaluator=src["evaluator"],
        )
        # Default eval.sh is auto-generated and must be chmod 755
        assert (exp_dir / "eval.sh").stat().st_mode & 0o111

    def test_cognition_can_be_a_text_file(self, tmp_path):
        # The cross-project rule: users often pass a paper.md, not a script
        paper = tmp_path / "paper.md"
        paper.write_text("# Paper\nKey insight: bigger is better.")
        src = self._make_demo_files(tmp_path)
        exp_dir = build_experiment_folder(
            name="t",
            base_dir=tmp_path,
            problem=src["problem"],
            initial_program=src["initial"],
            evaluator=src["evaluator"],
            cognition=paper,
        )
        # The auto-generated init_cognition.py must reference the paper path
        # (it embeds the path, not the content, which is read lazily)
        content = (exp_dir / "init_cognition.py").read_text()
        assert "paper.md" in content
        # The script must read the file at runtime (not embed content)
        assert ".read_text" in content

    def test_missing_input_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="input file not found"):
            build_experiment_folder(
                name="t",
                base_dir=tmp_path,
                problem=tmp_path / "nope.md",
                initial_program=tmp_path / "initial.py",
                evaluator=tmp_path / "evaluator.py",
            )


# --- build_config ---

class TestBuildConfig:
    def test_minimal_config(self):
        cfg = build_config(
            experiment_name="t",
            provider="minimax",
            base_url="https://api.minimax.io/v1",
            api_key="sk-test",
            model="MiniMax-M3",
        )
        assert cfg["experiment_name"] == "t"
        assert cfg["api"]["model"] == "MiniMax-M3"
        assert cfg["api"]["base_url"] == "https://api.minimax.io/v1"
        assert cfg["pipeline"]["sample_n"] == 3   # default
        # Pipeline config has the right agent toggles
        assert cfg["pipeline"]["agents"]["researcher"] is True
        assert cfg["pipeline"]["agents"]["manager"] is False
        # Sampling default is island (MAP-Elites), not UCB1
        assert cfg["database"]["sampling"]["algorithm"] == "island"

    def test_thinking_effort(self):
        cfg = build_config(
            experiment_name="t",
            provider="minimax",
            base_url="https://api.minimax.io/v1",
            api_key="sk-test",
            model="MiniMax-M3",
            thinking_effort="high",
        )
        # thinking_effort must flow into extra_body (NOT top-level api)
        # because the OpenAI SDK rejects unknown top-level kwargs
        assert "extra_body" in cfg["api"]
        assert cfg["api"]["extra_body"]["thinking"] == {"type": "enabled", "effort": "high"}

    def test_per_agent_thinking(self):
        cfg = build_config(
            experiment_name="t",
            provider="minimax",
            base_url="https://api.minimax.io/v1",
            api_key="sk-test",
            model="MiniMax-M3",
            per_agent_thinking={
                "researcher": "high",
                "manager": "high",
                "engineer": "low",
                "analyzer": "low",
            },
        )
        assert cfg["api"]["extra_body"]["thinking"]["effort"] == "low"  # default fallback
        assert cfg["api"]["extra_body"]["thinking"]["_per_agent"]["researcher"] == "high"


# --- Stop conditions ---

class TestStopConditions:
    def test_max_rounds(self):
        cfg = StopConfig(max_rounds=5)
        state = StopState()
        # Round 3 of 5 — keep going
        assert check_stop(cfg, state, current_round=3) is None
        # Round 5 — stop
        reason = check_stop(cfg, state, current_round=5)
        assert reason is not None
        assert reason.reason == "max_rounds"

    def test_max_hours(self):
        cfg = StopConfig(max_hours=0.001)  # 3.6s
        state = StopState()
        state.start_time = time.time() - 10  # backdated 10s — over budget
        reason = check_stop(cfg, state, current_round=1)
        assert reason is not None
        assert reason.reason == "max_hours"

    def test_max_hours_not_yet(self):
        cfg = StopConfig(max_hours=1.0)
        state = StopState()
        reason = check_stop(cfg, state, current_round=5)
        assert reason is None

    def test_plateau(self):
        cfg = StopConfig(plateau_k=2)
        state = StopState(best_score=1.0, rounds_since_improvement=2)
        reason = check_stop(cfg, state, current_round=1)
        assert reason is not None
        assert reason.reason == "plateau"

    def test_threshold(self):
        cfg = StopConfig(threshold=2.0)
        state = StopState(best_score=2.5)
        reason = check_stop(cfg, state, current_round=1)
        assert reason is not None
        assert reason.reason == "threshold"

    def test_composite_threshold_wins(self):
        # When multiple conditions are satisfied, threshold is most decisive
        cfg = StopConfig(max_rounds=5, plateau_k=2, threshold=2.0)
        state = StopState(best_score=2.5, rounds_since_improvement=10)
        reason = check_stop(cfg, state, current_round=3)
        assert reason is not None
        assert reason.reason == "threshold"

    def test_composite_plateau_before_max_rounds(self):
        cfg = StopConfig(max_rounds=10, plateau_k=2)
        state = StopState(best_score=1.0, rounds_since_improvement=2)
        reason = check_stop(cfg, state, current_round=3)
        assert reason is not None
        assert reason.reason == "plateau"


# --- Eval signal check ---

class TestEvalSignalCheck:
    def test_healthy(self):
        scores = [1.0, 1.5, 2.0, 2.5, 3.0]
        r = eval_signal_check(scores)
        assert r.ok is True
        assert r.constant_output is False
        assert r.tiny_range is False

    def test_constant_output(self):
        scores = [1.0, 1.0, 1.0, 1.0, 1.0]
        r = eval_signal_check(scores)
        assert r.ok is False
        assert r.constant_output is True
        assert "no signal" in r.warning_message.lower()

    def test_tiny_range(self):
        scores = [1.0, 1.01, 1.02, 1.005, 1.015]
        r = eval_signal_check(scores)
        assert r.ok is False
        assert r.tiny_range is True
        assert "too tight" in r.warning_message.lower()

    def test_all_nan(self):
        scores = [float("nan")] * 5
        r = eval_signal_check(scores)
        assert r.ok is False
        assert r.all_nan is True

    def test_empty(self):
        r = eval_signal_check([])
        assert r.ok is True  # No signal to check — let the loop run

    def test_high_variance(self):
        # Note: this test depends on the heuristic threshold; tune if needed
        scores = [1.0, 1.0, 1.0, 1.0, 100.0]
        r = eval_signal_check(scores)
        # Could be flagged high_variance OR tiny_range depending on which check
        # fires first. Both indicate weak signal.
        assert r.ok is False


# --- RunOptions ---

class TestRunOptions:
    def test_defaults(self):
        from asi_evolve.runner import RunOptions
        opts = RunOptions(
            name="t",
            problem=Path("/tmp/x.md"),
            initial_program=Path("/tmp/x.py"),
            evaluator=Path("/tmp/x.py"),
        )
        assert opts.provider == "minimax"
        assert opts.base_url == "https://api.minimax.io/v1"
        assert opts.model == "MiniMax-M3"
        assert opts.max_rounds == 50

    def test_runner_lifecycle(self):
        from asi_evolve.runner import Runner, RunOptions
        opts = RunOptions(
            name="t",
            problem=Path("/tmp/x.md"),
            initial_program=Path("/tmp/x.py"),
            evaluator=Path("/tmp/x.py"),
        )
        runner = Runner(opts)
        assert runner._stop_requested is False
        runner.request_stop()
        assert runner._stop_requested is True
