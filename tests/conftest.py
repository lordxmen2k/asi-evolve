"""pytest config — exclude the heavy vendored package from collection."""
import sys
from pathlib import Path

# Add src to path
src = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src))


collect_ignore = [
    str(src / "asi_evolve" / "_vendor"),
]
