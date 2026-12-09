#!/usr/bin/env bash
# Verify the corrected task contract and real public setup before new collection.
set -euo pipefail

python competition/rlvr/runtime_probe.py
timeout --signal=TERM --kill-after=90s 900s python -m competition.rlvr.public_scoring_probe run
ruff check .
pytest -m cpu tests/cpu/conventions
pytest -m cpu tests/cpu/competition
