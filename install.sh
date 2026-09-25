#!/usr/bin/env bash
# asi-evolve install helper
#
# Builds the wheel and installs it into the Python that's currently active
# (i.e., whichever `python` resolves to on PATH). No venv required.
#
# Usage:
#   ./install.sh
#
# What it does:
#   1. Finds the Python that will be used to invoke asi-run (via `which python`).
#   2. Builds the wheel into ./dist/ via `python -m build --no-isolation`.
#   3. Installs the wheel via `python -m pip install --force-reinstall`.
#
# Why this script exists: Windows + Git Bash often has multiple Pythons
# on PATH (system 3.14, venv 3.11, MSYS Python, etc.). When you type
# `pip install`, it picks the first `pip` on PATH — which may not be the
# one you want. This script always uses `python -m pip` so the install
# lands in the same Python that `python` resolves to.

set -euo pipefail

# Locate the repo root (where this script lives)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Find the Python the user is invoking
PYTHON="$(command -v python)"
if [ -z "$PYTHON" ]; then
    echo "asi-evolve install: 'python' not found on PATH"
    exit 1
fi

PY_VERSION="$("$PYTHON" --version 2>&1)"
echo "asi-evolve install: using $PYTHON ($PY_VERSION)"

# Sanity-check we have build tooling
"$PYTHON" -c "import build" 2>/dev/null || {
    echo "asi-evolve install: 'build' not installed for this Python; installing..."
    "$PYTHON" -m pip install --quiet build
}

# Clean and rebuild
rm -rf dist/ build/ src/asi_evolve.egg-info/
"$PYTHON" -m build --no-isolation

# Install the freshly built wheel
WHEEL="$(ls dist/*.whl | head -1)"
echo "asi-evolve install: installing $WHEEL"
if ! "$PYTHON" -m pip install --force-reinstall "$WHEEL" 2>/dev/null; then
    echo "asi-evolve install: pip failed (probably network); retrying with --no-deps"
    "$PYTHON" -m pip install --force-reinstall --no-deps "$WHEEL"
fi

# Verify
echo ""
echo "asi-evolve install: verification"
"$PYTHON" -m asi_evolve --version

echo ""
echo "asi-evolve install: where the entry point landed"
"$PYTHON" -c "import sysconfig; print(' ', sysconfig.get_paths().get('scripts', 'unknown'))"
