#!/usr/bin/env bash
# Pass --smoke-only before endpoint readiness. Full decks respect ENDPOINT_READY.
set -euo pipefail

: "${HF_HOME:?Private Halo scratch HF_HOME is required}"
: "${RLVR_OUTPUT_DIR:?Private artifact output directory is required}"
reference_target="${HF_HOME%/}/../reference-packages"
export RLVR_REFERENCE_MANIFEST="$RLVR_OUTPUT_DIR/reference-runtime.json"
python -m competition.rlvr.reference_runtime install --target "$reference_target" --output "$RLVR_OUTPUT_DIR"
python -m competition.rlvr.reference_runtime install-public --target "${RLVR_PUBLIC_PYTHON_TARGET:-/tmp/halo-public-opencv}" --output "$RLVR_OUTPUT_DIR"
python -m competition.rlvr.reference_runtime preflight --output "$RLVR_OUTPUT_DIR/reference-preflight" --timeout 1800 "$@"
