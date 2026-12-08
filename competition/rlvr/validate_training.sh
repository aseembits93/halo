#!/usr/bin/env bash
set -euo pipefail

python competition/rlvr/runtime_probe.py
uv pip install --system --no-deps mini-swe-agent==2.4.6
python -m competition.rlvr.first_action --probe-tokenizer --output "$RLVR_OUTPUT_DIR/tokenizer-probe"
python -m competition.rlvr.training_smoke
python -m competition.rlvr.cuda_diagnostic
pytest -m cpu tests/cpu/competition
bash competition/rlvr/validate_harbor.sh
