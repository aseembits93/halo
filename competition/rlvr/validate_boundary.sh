#!/usr/bin/env bash
set -euo pipefail

python competition/rlvr/runtime_probe.py
uv pip install --system --no-deps mini-swe-agent==2.4.6
if ! command -v strace >/dev/null; then
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends strace
fi
strace --version | head -1

# These are independent diagnostics; preserve all evidence, then fail if any phase failed.
validation_status=0
run_phase() {
  phase_name="$1"
  shift
  if "$@"; then
    phase_code=0
  else
    phase_code=$?
    validation_status=1
  fi
  printf '{"phase":"%s","exit_code":%d}\n' "$phase_name" "$phase_code" >> "$RLVR_OUTPUT_DIR/phases.jsonl"
}
run_phase cuda python -m competition.rlvr.cuda_diagnostic
run_phase cpu pytest -m cpu tests/cpu/competition
run_phase harbor bash competition/rlvr/validate_harbor.sh
run_phase policy python -m competition.rlvr.policy_probe
exit "$validation_status"
