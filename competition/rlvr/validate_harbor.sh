#!/usr/bin/env bash
set -euo pipefail

source_dir="$PWD"
halo_python="$(command -v python)"
harbor_target="$TMPDIR/halo-harbor-deps"
uv --no-config pip install --python "$halo_python" --target "$harbor_target" \
  'harbor @ https://files.pythonhosted.org/packages/91/47/2c2dffef319bfc42ba409689b1018eeda8ea6f664c3df37355443c4b7328/harbor-0.27.0-py3-none-any.whl#sha256=79c4eea06e02229e36d85a584b447c907f936b52c02368ded9d0a1bb27bd3a00'
uv --no-config pip freeze --target "$harbor_target" > "$RLVR_OUTPUT_DIR/harbor-dependencies.txt"
PYTHONPATH="$harbor_target:$source_dir" PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  "$halo_python" -m pytest -c /dev/null --confcutdir="$source_dir/tests/cpu/competition" \
  "$source_dir/tests/cpu/competition/test_rlvr_harbor.py" -q
