#!/usr/bin/env bash
set -euo pipefail

python competition/rlvr/runtime_probe.py
# The optional harness adds no dependency updates to the Halo image.
uv pip install --system --no-deps mini-swe-agent==2.4.6
ruff check .
ruff format --check .
pytest -m cpu tests/cpu/competition tests/cpu/conventions
