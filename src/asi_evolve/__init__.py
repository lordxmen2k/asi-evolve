"""asi-evolve — Pythonic wrapper around the ASI_Evolve evolutionary-search framework.

Drop a problem, an initial candidate, and an evaluator script. asi-evolve runs the
autonomous loop until it finds a better solution. CLI or `--serve` web dashboard.

Vendored upstream: GAIR-NLP/ASI_Evolve @ fb8a67e (Apache 2.0).
This wrapper layer: MIT (see LICENSE).
"""

__version__ = "0.1.0"

# Vendored upstream package — kept as a sub-package so its internal relative
# imports (`from ..utils.config import ...`) continue to resolve unchanged.
# The two absolute `from Evolve.X` imports in upstream main.py and the demo
# init_cognition.py were rewritten at vendoring time to point here.
from asi_evolve._vendor.ASI_Evolve import pipeline as _pipeline  # noqa: F401

# Re-export the vendored Pipeline and helpers at the wrapper top level so
# `from asi_evolve import Pipeline` works for advanced users.
from asi_evolve._vendor.ASI_Evolve.pipeline import Pipeline  # noqa: F401
