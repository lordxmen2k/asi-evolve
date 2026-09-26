"""Smoke test: verify the wrapper imports + CLI parsing work end-to-end.

This test does NOT make LLM calls — it exercises the wrapper skeleton.
The full e2e with real LLM calls is in scripts/smoke_test.sh and is run
separately against a real API key.
"""
import subprocess
import sys
from pathlib import Path


def test_package_imports():
    """asi_evolve must import cleanly."""
    import asi_evolve
    assert asi_evolve.__version__ == "0.1.16"

    # Vendored upstream is reachable
    from asi_evolve import Pipeline
    assert Pipeline is not None


def test_help_output():
    """asi-run --help must exit 0 with a complete listing."""
    result = subprocess.run(
        ["asi-run", "--help"],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0
    assert "--problem" in result.stdout
    assert "--evaluator" in result.stdout
    assert "--provider" in result.stdout
    assert "--thinking-effort" in result.stdout
    assert "--serve" in result.stdout


def test_version_flag():
    """`asi-run --version` (and `-V`) must print version + exit 0, WITHOUT
    requiring --problem / --initial / --evaluator. v0.1.4 added this."""
    import asi_evolve
    for flag in ("--version", "-V"):
        result = subprocess.run(
            ["asi-run", flag],
            capture_output=True, text=True, timeout=30,
        )
        assert result.returncode == 0, f"{flag} should exit 0, got {result.returncode}"
        out = (result.stdout + result.stderr).strip()
        assert asi_evolve.__version__ in out, (
            f"expected {asi_evolve.__version__} in output, got: {out!r}"
        )
        # argparse's `version` action also prints the program name
        assert "asi-evolve" in out


def test_missing_args_errors():
    """asi-run without required args must exit non-zero (kronos-finance fail-fast rule)."""
    # Pass /dev/null as stdin so argparse doesn't hang
    result = subprocess.run(
        ["asi-run", "--api-key", "sk-test"],
        capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL,
    )
    # argparse exits 2 on missing required
    assert result.returncode == 2


def test_missing_input_file_errors(tmp_path):
    """asi-run --problem /tmp/nope.md ... should fail-fast with a clear message."""
    result = subprocess.run(
        [
            "asi-run",
            "--problem", str(tmp_path / "does-not-exist.md"),
            "--initial", str(tmp_path / "init.py"),
            "--evaluator", str(tmp_path / "eval.py"),
            "--api-key", "sk-test",
        ],
        capture_output=True, text=True, timeout=30,
    )
    # Either: fail-fast validation (exit 2) OR argparse rejected it
    assert result.returncode != 0
    # The failure message should reference the missing file
    assert "not found" in (result.stderr + result.stdout).lower()


def test_pip_install_via_metadata():
    """Verify pyproject.toml metadata is valid."""
    import asi_evolve
    assert hasattr(asi_evolve, "__version__")
    assert asi_evolve.__version__


def test_python_m_asi_evolve():
    """`python -m asi_evolve` is the canonical entry point — works regardless
    of which Python has the asi-run.exe entry point installed. Solves the
    'multiple Python installs on Windows' shadow problem.

    This is the entry point the user should use when the asi-run.exe shim
    lands in the wrong Python (e.g. system 3.14 vs venv 3.11).
    """
    result = subprocess.run(
        [sys.executable, "-m", "asi_evolve", "--version"],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, (
        f"`python -m asi_evolve --version` must exit 0, got {result.returncode}\n"
        f"stdout: {result.stdout}\nstderr: {result.stderr}"
    )
    import asi_evolve
    assert asi_evolve.__version__ in (result.stdout + result.stderr), (
        f"expected version in output, got {result.stdout!r}"
    )


def test_python_m_asi_evolve_help():
    """`python -m asi_evolve --help` lists all the v0.1.4 flags + providers."""
    result = subprocess.run(
        [sys.executable, "-m", "asi_evolve", "--help"],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0
    out = result.stdout
    # v0.1.4 resilience knobs
    assert "--inter-call-delay" in out
    assert "--max-consecutive-connection-failures" in out
    # v0.1.4 local-model providers
    assert "ollama" in out
    assert "lmstudio" in out
    assert "llamacpp" in out
    assert "vllm" in out
    assert "koboldcpp" in out
    assert "textgen" in out
