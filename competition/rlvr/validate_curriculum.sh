#!/usr/bin/env bash
# Check the scaffolded study before collecting model-generated episodes.
set -euo pipefail

python competition/rlvr/runtime_probe.py
uv --no-config pip install --system --no-deps mini-swe-agent==2.4.6
ruff check .
pytest -m cpu tests/cpu/conventions
pytest -m cpu tests/cpu/competition
timeout --signal=TERM --kill-after=90s 900s python -m competition.rlvr.curriculum_probe
