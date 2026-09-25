"""asi_evolve.__main__ — lets users run `python -m asi_evolve` without depending on the
asi-run.exe console-script entry point.

The problem this solves: on Windows + Git Bash, `pip install` lands the
asi-run.exe console script in *whichever Python pip is bound to*, not
necessarily the venv the user is actually working in. If the user has
multiple Python installs (system 3.14 + venv 3.11 + MSYS Python, etc.),
PATH ordering makes `asi-run` resolve to the wrong interpreter's script,
and the user's venv stays on an old version.

This module gives a foolproof way to invoke asi-evolve that always uses
the Python that's currently running:

    python -m asi_evolve --version
    python -m asi_evolve --problem ... --initial ... --evaluator ...

It works regardless of which Python is invoked, which `pip` is on PATH,
or whether `asi-run.exe` was installed into a different Python's
site-packages.
"""
import sys

from asi_evolve.cli import main

if __name__ == "__main__":
    sys.exit(main())
