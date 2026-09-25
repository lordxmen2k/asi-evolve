"""Score a reverse_string implementation on a small test suite."""
import json
import random
import string
import sys
from pathlib import Path


def evaluate(code_path):
    namespace = {}
    with open(code_path, "r", encoding="utf-8") as f:
        exec(f.read(), namespace)
    fn = namespace.get("reverse_string")
    if fn is None:
        return {"success": False, "eval_score": 0.0, "error": "no reverse_string"}

    cases = [
        ("hello", "olleh"),
        ("", ""),
        ("a", "a"),
        ("abc", "cba"),
        ("racecar", "racecar"),
    ]
    random.seed(42)
    for _ in range(20):
        n = random.randint(5, 30)
        s = "".join(random.choices(string.ascii_lowercase, k=n))
        cases.append((s, s[::-1]))

    correct = 0
    for s, expected in cases:
        try:
            if fn(s) == expected:
                correct += 1
        except Exception:
            pass

    score = correct / len(cases)
    return {
        "success": True,
        "eval_score": float(score),
        "score": float(score),
        "correct": correct,
        "total": len(cases),
    }


if __name__ == "__main__":
    result = evaluate(sys.argv[1])
    Path("results.json").write_text(json.dumps(result, indent=2))
    print(f"eval_score: {result.get('eval_score', 0.0):.4f}")
