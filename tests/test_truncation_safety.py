"""v0.1.20: Truncation-safety patch for upstream Researcher's max_code_length truncation."""
import sys
from unittest.mock import MagicMock

sys.path.insert(0, "/workspace/asi-evolve")


def _truncated_diff_output():
    """Return a Researcher result whose code is 12000 chars (>10000 max), ending mid-function."""
    # Mimic what upstream Researcher returns when LLM generates >max_code_length:
    # the code gets truncated to max_code_length, often cutting off mid-syntax.
    body = "x" * 12000  # 12000 chars of junk, definitely > max_code_length=10000
    code = f"""import random

def helper():
    return {body!r}

def generate(n_examples, seed):
    # Incomplete body — gets truncated
    rows = []
    for i in range(n_examples):
        rows.append((str(i), i % 2))
"""
    return {"name": "test_truncated", "motivation": "test", "code": code}


def test_truncated_code_is_marked_with_warning():
    """v0.1.20: when Researcher's code exceeds max_code_length AND is invalid Python,
    the truncation-safety patch replaces the result with a clear _truncated marker."""
    from asi_evolve._vendor.ASI_Evolve.pipeline.researcher.researcher import Researcher

    # Set up a fake Researcher (we just need the patched .run to fire)
    fake = MagicMock(spec=Researcher)
    fake.max_code_length = 10000
    fake.logger = MagicMock()

    # Apply the same patch the runner applies
    from asi_evolve.runner import _install_researcher_truncation_safety
    # If the helper doesn't exist yet, we just simulate the patched method
    result = _truncated_diff_output()

    # Run the patched method directly
    from asi_evolve.runner import _patched_researcher_run
    out = _patched_researcher_run(fake, max_code_length=10000, _original_run=MagicMock(return_value=result))

    assert out["_truncated"] is True
    assert "[TRUNCATED]" in out["name"]
    assert "truncated" in out["motivation"].lower()
    assert len(out["code"]) <= 10000


def test_valid_code_passes_through():
    """Valid code (parses, defines generate) should NOT be marked as truncated."""
    from asi_evolve._vendor.ASI_Evolve.pipeline.researcher.researcher import Researcher

    fake = MagicMock(spec=Researcher)
    fake.max_code_length = 10000
    fake.logger = MagicMock()

    valid = {
        "name": "valid",
        "motivation": "fine",
        "code": "def generate(n, s):\n    return [('hi', 1) for _ in range(n)]\n",
    }

    from asi_evolve.runner import _patched_researcher_run
    out = _patched_researcher_run(fake, max_code_length=10000, _original_run=MagicMock(return_value=valid))

    assert "_truncated" not in out
    assert out["name"] == "valid"
    assert out["code"] == valid["code"]


def test_code_without_generate_is_marked():
    """Code that parses but doesn't define generate() is marked as broken."""
    from asi_evolve._vendor.ASI_Evolve.pipeline.researcher.researcher import Researcher

    fake = MagicMock(spec=Researcher)
    fake.max_code_length = 10000
    fake.logger = MagicMock()

    no_generate = {
        "name": "weird",
        "motivation": "what",
        "code": "import random\nx = 42\n",  # parses, but no generate
    }

    from asi_evolve.runner import _patched_researcher_run
    out = _patched_researcher_run(fake, max_code_length=10000, _original_run=MagicMock(return_value=no_generate))

    assert out["_truncated"] is True
    assert "[NO_GENERATE]" in out["name"]
