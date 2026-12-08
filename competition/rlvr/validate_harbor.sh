#!/usr/bin/env bash
set -euo pipefail

source_dir="$PWD"
halo_python="$(command -v python)"
harbor_target="$TMPDIR/halo-harbor-deps"
uv --no-config pip install --python "$halo_python" --target "$harbor_target" \
  --requirement competition/rlvr/harbor-requirements.txt
uv --no-config pip freeze --target "$harbor_target" > "$RLVR_OUTPUT_DIR/harbor-dependencies.txt"
PYTHONPATH="$harbor_target:$source_dir" PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  "$halo_python" -m pytest -c /dev/null --confcutdir="$source_dir/tests/cpu/competition" \
  "$source_dir/tests/cpu/competition/test_rlvr_harbor.py" -q
