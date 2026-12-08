#!/usr/bin/env bash
set -euo pipefail

python competition/rlvr/runtime_probe.py
uv pip install --system --no-deps mini-swe-agent==2.4.6
ruff check .
ruff format --check .
bash scripts/docs/check_links.sh
RLVR_SANDBOX_TESTS=1 pytest -m cpu tests/cpu/competition
python -m competition.rlvr.sandbox --gpu-probe --timeout 300
python -m competition.rlvr.first_action --probe-tokenizer --output "$RLVR_OUTPUT_DIR/tokenizer-probe"
python -m competition.rlvr.training_smoke
