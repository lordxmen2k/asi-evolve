from pathlib import Path

_STUB_TEMPLATE = '''# -*- coding: utf-8 -*-
"""Auto-generated init_cognition.py - chunks a text file by
markdown headings / blank-line-separated paragraphs and adds each
chunk as a separate CognitionItem so retrieval is fine-grained."""
import re
from pathlib import Path
from asi_evolve._vendor.ASI_Evolve.cognition.cognition import Cognition
from asi_evolve._vendor.ASI_Evolve.utils.structures import CognitionItem
from pathlib import Path as _Path

_SOURCE = _Path("__SOURCE_PATH__")
_TEXT = _SOURCE.read_text(encoding='utf-8')
_NAME = _SOURCE.stem


def _chunks(text):
    """Split text into chunks for fine-grained retrieval."""
    sections = re.split(r'\\n(?=#{1,6} )', text)
    out = []
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.split('\\n')
        title = lines[0].lstrip('# ').strip() if lines and lines[0].startswith('#') else ''
        body_lines = lines[1:] if title else lines
        body = '\\n'.join(l for l in body_lines if l.strip()).strip()
        if not body:
            continue
        if len(body) <= 1500:
            out.append((title, body))
        else:
            numbered = re.split(r'\\n(?=\\d+\\.\\s)', body)
            if len(numbered) > 1:
                for p in numbered:
                    p = p.strip()
                    if p and len(p) > 50:
                        out.append(((title or '') + ' (item)', p))
            else:
                paras = [p.strip() for p in re.split(r'\\n\\n+', body) if p.strip()]
                for p in paras:
                    if len(p) > 100:
                        out.append((title, p))
    if not out:
        out.append(('', text.strip()))
    return out


def init_cognition(storage_dir):
    cog = Cognition(storage_dir=storage_dir)
    cog.reset()
    chunks = _chunks(_TEXT)
    for i, (title, body) in enumerate(chunks):
        cog.add(CognitionItem(
            content=body,
            source=_NAME,
            metadata={'chunk_index': i, 'title': title},
        ))
    cog._save()
    return cog


if __name__ == '__main__':
    # The wrapper passes _STORAGE_DIR via init_globals when invoking
    # runpy in-process. If the user runs this file directly as a
    # subprocess, fall back to the directory next to this file
    # (the experiment dir), which is the conventional layout.
    import sys as _sys
    from pathlib import Path as _P
    storage = globals().get('_STORAGE_DIR') or str(_P(__file__).parent / 'cognition_data')
    cog = init_cognition(storage)
    print(f'Loaded {len(cog)} cognition items from {_SOURCE.name}', file=_sys.stdout)
'''


def _make_cognition_init_stub(cognition_src) -> str:
    """Stub generator — returns the init_cognition.py as a string with
    the source path substituted in."""
    from pathlib import Path
    p = Path(cognition_src).resolve()
    out = _STUB_TEMPLATE.replace("__SOURCE_PATH__", str(p))
    if not out.endswith("\n"):
        out += "\n"
    return out
