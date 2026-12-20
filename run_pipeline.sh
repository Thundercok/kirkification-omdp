#!/usr/bin/env bash
# ==============================================================================
# Thin shell wrapper forwarding legacy flags to the unified `omdp` Python CLI.
# Prefer invoking `omdp --help` directly after `pip install -e .`
# ==============================================================================

set -euo pipefail

CONFIG_FILE="${OMDP_CONFIG:-config.yaml}"

if command -v omdp >/dev/null 2>&1; then
    OMDP_CMD=(omdp)
else
    PYTHON_BIN="${PYTHON_BIN:-python3}"
    export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
    OMDP_CMD=("$PYTHON_BIN" -m omdp)
fi

if [ $# -eq 0 ]; then
    exec "${OMDP_CMD[@]}" --help
fi

case "$1" in
    --all)
        shift
        exec "${OMDP_CMD[@]}" run --config "$CONFIG_FILE" --from-step 1 --to-step 7 "$@"
        ;;
    --step)
        shift
        STEP="${1:?Missing step number (1-7)}"
        shift
        exec "${OMDP_CMD[@]}" run --config "$CONFIG_FILE" --from-step "$STEP" --to-step "$STEP" "$@"
        ;;
    --smoke-test)
        shift
        exec "${OMDP_CMD[@]}" smoke-test --config "$CONFIG_FILE" "$@"
        ;;
    --mock-data)
        shift
        exec "${OMDP_CMD[@]}" mock-data --config "$CONFIG_FILE" "$@"
        ;;
    --status)
        shift
        exec "${OMDP_CMD[@]}" status --config "$CONFIG_FILE" "$@"
        ;;
    *)
        exec "${OMDP_CMD[@]}" "$@"
        ;;
esac
