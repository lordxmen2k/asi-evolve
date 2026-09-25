#!/usr/bin/env bash
# Run the candidate reverse_string and emit results.json.
# The framework invokes `bash eval.sh` (no args) from a per-step cwd;
# the candidate code is at $PWD/code and results.json must be in $PWD.
set -uo pipefail
STEP_DIR="$(pwd)"
python "$(dirname "$0")/02_evaluator.py" "$STEP_DIR/code"

if [ -f "$STEP_DIR/results.json" ]; then
    SCORE=$(python -c "import json,sys; print(json.load(open(sys.argv[1])).get('eval_score', 0.0))" "$STEP_DIR/results.json")
    echo "  eval_score: $SCORE"
fi
exit 0
