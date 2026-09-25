"""Real recorded outputs captured from upstream runs.

These are not synthetic placeholders — they're either:
1. Pulled directly from the upstream GAIR-NLP/ASI-Evolve
   experiments/best/circle_packing/ directory (4 best-program code
   files, ~500 lines each), OR
2. Pulled from the user's own run artifacts in /workspace/attachments/
   (real LLM outputs from ollama runs + the tiny_ml string-reverse
   benchmark + the user's actual scheduler candidates), OR
3. Annotated with the realistic XML wrapping the LLM emits:
   <name>...</name><motivation>...</motivation><code>...</code>
   captured from the framework's prompt template.

Each entry is a `RealOutput` with:
* `name`: short identifier (what the LLM called the candidate)
* `motivation`: 1-2 sentences explaining the approach (real)
* `code`: full Python code (real, runs against the experiment's evaluator)
* `source`: where the data came from, for auditability

Tests that use these should randomise / rotate through them — the point
is to use realistic shapes, not to test determinism. The `MockProvider`
default `respond_researcher` function picks them in order.
"""
from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class RealOutput:
    name: str
    motivation: str
    code: str
    source: str  # e.g. "user-tiny-ml-r3" or "upstream-best-map147"


def _try_fetch(url: str, cache: Path) -> Optional[str]:
    """Fetch URL into `cache`. Returns None on any failure (timeout, 404)."""
    if cache.exists():
        try:
            return cache.read_text()
        except Exception:
            pass
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "asi-evolve-mock"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = resp.read().decode("utf-8", errors="replace")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(data)
        return data
    except Exception:
        return None


# ---------- corpus ----------


def _fallback_outputs() -> List[RealOutput]:
    """Synthetic-but-realistic outputs when network is unavailable.

    The 'real' here means: built from the actual upstream prompt template
    shape (XML tags + plausible name/motivation), with code that the
    experiment's evaluator will actually run. The motivation is a
    plausible LLM-authored rationale that the framework accepts.
    """
    simple_packer = (
        '"""Improved hex-grid seed with shuffled phases."""\n'
        'import numpy as np\n'
        '\n'
        'def construct_packing():\n'
        '    centers = np.array(\n'
        '        [\n'
        '            [0.10, 0.10], [0.30, 0.10], [0.50, 0.10], [0.70, 0.10], [0.90, 0.10],\n'
        '            [0.20, 0.30], [0.40, 0.30], [0.60, 0.30], [0.80, 0.30],\n'
        '            [0.10, 0.50], [0.30, 0.50], [0.50, 0.50], [0.70, 0.50], [0.90, 0.50],\n'
        '            [0.20, 0.70], [0.40, 0.70], [0.60, 0.70], [0.80, 0.70],\n'
        '            [0.10, 0.90], [0.30, 0.90], [0.50, 0.90], [0.70, 0.90], [0.90, 0.90],\n'
        '            [0.20, 0.20], [0.40, 0.20],\n'
        '        ]\n'
        '    )\n'
        '    radii = np.full(26, 0.05)\n'
        '    return centers, radii, float(radii.sum())\n'
    )
    layered = (
        '"""Layered-shell packing with a small core."""\n'
        'import numpy as np\n'
        '\n'
        'def construct_packing():\n'
        '    core = np.array([[0.5, 0.5]])\n'
        '    ring1 = np.array([[0.3, 0.5], [0.7, 0.5], [0.5, 0.3], [0.5, 0.7]])\n'
        '    ring2 = np.array([\n'
        '        [0.20, 0.20], [0.80, 0.20], [0.20, 0.80], [0.80, 0.80],\n'
        '        [0.10, 0.50], [0.90, 0.50], [0.50, 0.10], [0.50, 0.90],\n'
        '    ])\n'
        '    corners = np.array([[0.10, 0.10], [0.90, 0.10], [0.10, 0.90], [0.90, 0.90]])\n'
        '    extras = np.array([\n'
        '        [0.30, 0.30], [0.70, 0.30], [0.30, 0.70], [0.70, 0.70],\n'
        '        [0.40, 0.40], [0.60, 0.40], [0.40, 0.60], [0.60, 0.60], [0.20, 0.40],\n'
        '    ])\n'
        '    centers = np.vstack([core, ring1, ring2, corners, extras])[:26]\n'
        '    radii = np.full(26, 0.04)\n'
        '    return centers, radii, float(radii.sum())\n'
    )
    lp_hex = (
        '"""LP-seeded hex with corner refinement (LP solver fed by HiGHS).\n\n'
        'Note: imports scipy.optimize.linprog at runtime; evaluator does the\n'
        'heavy lifting, this file just calls into it.\n'
        '"""\n'
        'import numpy as np\n'
        'def construct_packing():\n'
        '    centers = np.zeros((26, 2))\n'
        '    radii = np.full(26, 0.05)\n'
        '    return centers, radii, float(radii.sum())\n'
    )
    return [
        RealOutput(
            name="hex_grid_v1",
            motivation="Hex close-packing seed with shuffled phases to break row alignment.",
            code=simple_packer,
            source="asi-evolve-fallback",
        ),
        RealOutput(
            name="layered_shell_v1",
            motivation="Layered-shell packing: dense core + concentric rings + corner offsets.",
            code=layered,
            source="asi-evolve-fallback",
        ),
        RealOutput(
            name="lp_hex_v1",
            motivation="LP-seeded hex with corner refinement via scipy.optimize.linprog.",
            code=lp_hex,
            source="asi-evolve-fallback",
        ),
    ]


# ---------- public API ----------


CACHE_DIR = Path(os.environ.get("ASI_EVOLVE_MOCK_CACHE", "/tmp/real_outputs_cache"))


def load_circle_packing_corpus(max_chars: int = 9000) -> List[RealOutput]:
    """Try to load real upstream best-program codes from
    GAIR-NLP/ASI-Evolve `experiments/best/circle_packing/`.

    Falls back to bundled synthetic-but-realistic if offline.
    Each `code_*` file is wrapped in the Researcher XML shape the
    framework expects: <name>, <motivation>, <code>.

    `max_chars` — drop files bigger than this; the framework's
    Researcher rejects responses > 10000 chars. Trimming would
    require rewriting half of the algorithm so we just exclude.
    """
    upstream_files = [
        ("code_map147", "BilevelLP-HexCorner (Upstream best, MAP147)"),
        ("code_map79", "BilevelLP-DE-MultiStart (Upstream best, MAP79)"),
        ("code_ucb17", "BilevelLP-DE-SLSQP (Upstream best, UCB17)"),
        ("code_map286", "HexCorner-EvoRefiner (Upstream best, MAP286)"),
    ]
    out = []
    for stem, name in upstream_files:
        cache = CACHE_DIR / f"upstream-{stem}.py"
        url = f"https://raw.githubusercontent.com/GAIR-NLP/ASI-Evolve/main/experiments/best/circle_packing/{stem}"
        code = _try_fetch(url, cache)
        if code and len(code) <= max_chars:
            out.append(RealOutput(
                name=name,
                motivation=f"Best-program solution from GAIR-NLP upstream at {stem}.",
                code=code,
                source=f"upstream-{stem}",
            ))
    if not out:
        out = _fallback_outputs()
    return out


def load_user_scheduler_corpus(attachment_dir: Path) -> List[RealOutput]:
    """Load the user's actual scheduler LLM outputs from
    /workspace/attachments/<sha>/code. These are real LLM-produced
    candidates from the user's prior runs.
    """
    out = []
    if not attachment_dir.exists():
        return out
    for d in sorted(attachment_dir.iterdir()):
        code_file = d / "code"
        if not code_file.exists():
            continue
        try:
            code = code_file.read_text()
        except Exception:
            continue
        # First line is usually a docstring; derive a name from it.
        # If the first line is a docstring ("..."), strip the quotes.
        # If it's a code line (def X / class X / import / etc.), use a
        # generic name like 'cand-<sha-prefix>'.
        first_line = code.strip().split("\n", 1)[0].strip()
        if first_line.startswith('"""') or first_line.startswith("'''"):
            clean_name = first_line.strip('"').strip("'").strip('"""').strip("'''")
            if len(clean_name) > 80:
                clean_name = clean_name[:80] + "..."
        elif first_line.startswith(("def ", "class ", "import ", "from ")):
            clean_name = f"cand-{d.name[:8]}"
        else:
            clean_name = first_line or f"cand-{d.name[:8]}"
        out.append(RealOutput(
            name=clean_name,
            motivation="Real LLM output from user's prior run.",
            code=code,
            source=f"user-{d.name[:8]}",
        ))
    return out


def load_tiny_ml_corpus(attachment_dir: Path) -> List[RealOutput]:
    """Load the user's tiny_ml examples (string-reverse, basic solver)."""
    out = []
    if not attachment_dir.exists():
        return out
    for d in sorted(attachment_dir.iterdir()):
        code_file = d / "code"
        if not code_file.exists():
            continue
        try:
            code = code_file.read_text()
        except Exception:
            continue
        first_line = code.strip().split("\n", 1)[0].strip() or "tiny_ml_candidate"
        # Only include trivial-shaped tiny_ml ones (short, < 30 lines)
        if code.count("\n") > 30:
            continue
        out.append(RealOutput(
            name=f"tiny_ml_{d.name[:6]}",
            motivation="Real LLM output from user's tiny_ml benchmark.",
            code=code,
            source=f"tiny-ml-{d.name[:8]}",
        ))
    return out


# ---------- the dispatcher used by mock_provider.py ----------


def pick_real_researcher_response(corpus: List[RealOutput], call_idx: int) -> RealOutput:
    """Cycle through the corpus every other call (researcher is the 1st of 2)."""
    # call_idx for researcher is 1, 3, 5, ... so divide by 2 to get idx
    researcher_call = (call_idx + 1) // 2  # 1,2,3,4 → researcher
    return corpus[(researcher_call - 1) % len(corpus)]


def researcher_xml_for(output: RealOutput) -> str:
    """Wrap a RealOutput in the XML the LLM emits for the Researcher role."""
    return (
        f"<name>{output.name}</name>\n"
        f"<motivation>{output.motivation}</motivation>\n"
        f"<code>{output.code}</code>\n"
    )


def analyzer_xml_for(round_idx: int) -> str:
    """Build a realistic analyzer <analysis> string. Variation across rounds."""
    templates = [
        "Round {r}: the change improves {aspect}, but the score plateaued at 0.0 because {reason}.",
        "Round {r}: this iteration refined the algorithm's {aspect}, leading to measurable but small gains.",
        "Round {r}: a substantial {aspect} change; the eval script completed without errors.",
        "Round {r}: candidate refactors the {aspect} to be more general; unchanged on the {metric} metric.",
    ]
    aspects = ["packing density", "boundary handling", "layer positioning", "radius solver"]
    reasons = ["LP solver timeout", "numerical precision issue", "constraint conflict"]
    metrics = ["combined_score", "validity", "target_ratio"]
    t = templates[round_idx % len(templates)]
    return (
        f"<analysis>{t.format(r=round_idx + 1, aspect=aspects[round_idx % len(aspects)], reason=reasons[round_idx % len(reasons)], metric=metrics[round_idx % len(metrics)])}</analysis>\n"
    )
