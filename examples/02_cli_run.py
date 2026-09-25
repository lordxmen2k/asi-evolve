"""Example 2 — CLI run from your own files (no library import).

================================================================================
WHAT THIS DEMONSTRATES
================================================================================

The CLI surface (`asi-run`) for users who already have problem.md,
initial_program.py, evaluator.py, and eval.sh on disk. This is the
path you'll use 99% of the time — the library import (Example 1) is
only needed when embedding asi-evolve inside another application.

This example creates the four files in a temp directory, then invokes
`asi-run` as a subprocess. Copy any of the file contents into your
own directory and run `asi-run` directly:

    mkdir my-project && cd my-project
    # ... write problem.md, initial.py, eval.sh, evaluator.py ...
    asi-run --problem problem.md --initial initial.py \
            --evaluator evaluator.py --eval-script eval.sh

================================================================================
USAGE
================================================================================

    export MINIMAX_API_KEY=sk-...

    python examples/02_cli_run.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


PROBLEM_MD = '''# Reverse a string

Given an input string `s`, return a new string with the characters in
reverse order. The function must be named `reverse_string` and accept
one positional argument. Return value is a string.
'''

INITIAL_PY = '''def reverse_string(s):
    """Naive baseline: return the input unchanged."""
    return s
'''

EVALUATOR_PY = '''import json, random, string, sys
from pathlib import Path

def evaluate(code_path):
    namespace = {}
    with open(code_path, "r", encoding="utf-8") as f:
        exec(f.read(), namespace)
    fn = namespace.get("reverse_string")
    if fn is None:
        return {"success": False, "eval_score": 0.0, "error": "no reverse_string"}

    cases = [("hello", "olleh"), ("", ""), ("a", "a"), ("abc", "cba"), ("racecar", "racecar")]
    random.seed(42)
    for _ in range(20):
        n = random.randint(5, 30)
        s = "".join(random.choices(string.ascii_lowercase, k=n))
        cases.append((s, s[::-1]))

    correct = sum(1 for s, exp in cases if (lambda: fn(s) == exp)())
    score = correct / len(cases)
    return {"success": True, "eval_score": float(score), "score": float(score),
            "correct": correct, "total": len(cases)}

if __name__ == "__main__":
    result = evaluate(sys.argv[1])
    Path("results.json").write_text(json.dumps(result, indent=2))
    print(f"eval_score: {result.get('eval_score', 0.0):.4f}")
'''

EVAL_SH = '''#!/usr/bin/env bash
# Framework invokes `bash eval.sh` (no args) from a per-step cwd;
# the candidate code is at $PWD/code.
set -uo pipefail
STEP_DIR="$(pwd)"
python "$(dirname "$0")/evaluator.py" "$STEP_DIR/code"

if [ -f "$STEP_DIR/results.json" ]; then
    SCORE=$(python -c "import json,sys; print(json.load(open(sys.argv[1])).get('eval_score', 0.0))" "$STEP_DIR/results.json")
    echo "  eval_score: $SCORE"
fi
exit 0
'''

COGNITION_MD = '''# String reversal tips

1. Python slicing is the cleanest approach: `s[::-1]`.
2. Don't use `reversed()` + join — slower.
3. The empty string must return an empty string.
4. Single-character strings must return themselves.
'''


def main() -> int:
    if not os.environ.get("MINIMAX_API_KEY"):
        print("Set MINIMAX_API_KEY first.", file=sys.stderr)
        return 2

    workdir = Path(tempfile.mkdtemp(prefix="asi-evolve-ex02-"))
    try:
        (workdir / "problem.md").write_text(PROBLEM_MD)
        (workdir / "initial_program.py").write_text(INITIAL_PY)
        (workdir / "evaluator.py").write_text(EVALUATOR_PY)
        (workdir / "eval.sh").write_text(EVAL_SH)
        (workdir / "eval.sh").chmod(0o755)
        (workdir / "cognition.md").write_text(COGNITION_MD)

        cmd = [
            sys.executable, "-m", "asi_evolve",
            "--problem",     str(workdir / "problem.md"),
            "--initial",     str(workdir / "initial_program.py"),
            "--evaluator",   str(workdir / "evaluator.py"),
            "--eval-script", str(workdir / "eval.sh"),
            "--cognition",   str(workdir / "cognition.md"),
            "--provider",    "minimax",
            "--base-url",    "https://api.minimax.io/v1",
            "--model",       "MiniMax-M3",
            "--max-rounds",  "2",
            "--max-consecutive-connection-failures", "3",
            "--name",        "example-02-cli",
            "--output",      str(workdir / "runs"),
        ]
        print(f"[example-02] files written to: {workdir}")
        print(f"[example-02] running: asi-run ...")
        rc = subprocess.call(cmd, cwd=str(workdir))
        if rc == 0:
            print(f"[example-02] winner: {(workdir / 'runs' / 'example-02-cli' / 'experiments' / 'example-02-cli' / 'steps' / 'best' / 'code').read_text()[:200]}")
        return rc
    finally:
        # Leave files for inspection if user wants; uncomment to auto-clean:
        # shutil.rmtree(workdir, ignore_errors=True)
        pass


if __name__ == "__main__":
    raise SystemExit(main())
