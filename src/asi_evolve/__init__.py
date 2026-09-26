"""asi-evolve — Pythonic wrapper around the ASI-Evolve evolutionary-search framework.

Drop a problem, an initial candidate, and an evaluator script. asi-evolve runs the
autonomous loop until it finds a better solution. CLI or `--serve` web dashboard.

Vendored upstream: GAIR-NLP/ASI-Evolve @ fb8a67e (Apache 2.0).
This wrapper layer: MIT (see LICENSE).
"""

__version__ = "0.1.20"

# IMPORTANT: do not eagerly import the vendored package here — it pulls in
# faiss-cpu, sentence-transformers, torch, numpy and takes ~20s to load.
# The `Pipeline` re-export is lazy so `asi-run --help` and pure-Python
# tooling stay fast.
def __getattr__(name):
    if name == "Pipeline":
        from asi_evolve._vendor.ASI_Evolve.pipeline import Pipeline as _Pipeline
        return _Pipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["Pipeline", "__version__"]
