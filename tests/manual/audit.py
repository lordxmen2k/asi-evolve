from asi_evolve import Pipeline, __version__
from asi_evolve.runner import Runner, RunOptions, StopReason
from asi_evolve.runner import (
    _extract_program_interface,
    _print_duplicate_warning,
    _make_cognition_init_stub,
    _node_eval_failed,
)
from asi_evolve.providers import detect_provider, _BASE_URL_PATTERNS
from asi_evolve._vendor.ASI_Evolve.cognition.cognition import Cognition
from asi_evolve._vendor.ASI_Evolve.utils.llm import CircuitBreakerTripped, _is_connection_error
from asi_evolve._vendor.ASI_Evolve.pipeline.engineer.engineer import _strip_markdown_fences, _shorten_eval_error
from asi_evolve._vendor.ASI_Evolve.database.embedding import EmbeddingService  # noqa
import httpx, tempfile
from pathlib import Path

print(f"asi_evolve {__version__}: all imports OK")
print(f"providers: {len(_BASE_URL_PATTERNS)} registered")
for url in ("http://localhost:11434/v1", "https://api.minimax.io/v1", "https://openrouter.ai/api/v1"):
    print(f"  detect({url}) -> {detect_provider(url)}")
e = httpx.RemoteProtocolError("x")
print(f"  httpx.RemoteProtocolError -> _is_connection_error={_is_connection_error(e)} (expected True)")

fenced = "\x60\x60\x60python\nfoo\n\x60\x60\x60"
print(f"  fence strip: input={fenced!r}")
print(f"             output={_strip_markdown_fences(fenced)!r}")
err = "Traceback (most recent call last):\n  File 'x.py', line 5\nKeyError: 'foo'"
print(f"  eval error: {_shorten_eval_error(err)!r}")

with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
    f.write("# Top\nintro\n\n## A\nbody a\n\n## B\nbody b\n")
    p = Path(f.name)
stub = _make_cognition_init_stub(p)
compile(stub, "<stub>", "exec")
print(f"  stub compiles OK, contains _chunks={'_chunks' in stub}, cog.reset={'cog.reset()' in stub}, cog.add={'cog.add(' in stub}")

src = Path("examples/bundled_circle_packing_demo/initial_program.py")
try:
    iface = _extract_program_interface(src)
    print(f"  program interface extracted: {len(iface)} chars, signature seen: {'def ' in iface}")
except Exception as ex:
    print(f"  program interface error: {ex}")
