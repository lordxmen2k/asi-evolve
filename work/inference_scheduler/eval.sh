#!/usr/bin/env bash
# Run the candidate scheduler and emit results.json.
set -e
CODE_FILE="$1"
RESULT_FILE="${2:-results.json}"
python3 "${CODE_FILE%/code}/../evaluator.py" "$CODE_FILE" > "$RESULT_FILE"
