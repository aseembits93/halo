#!/usr/bin/env bash
# Fixed trusted diagnostics and sampled-token audit; generated commands are never executed.
set -euo pipefail

python competition/rlvr/runtime_probe.py
uv pip install --system --no-deps mini-swe-agent==2.4.6
if ! command -v strace >/dev/null; then
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends strace
fi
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
run_phase cuda python -m competition.rlvr.cuda_diagnostic --bind-diagnostic
run_phase filesystem python -m competition.rlvr.filesystem_boundary
run_phase cpu pytest -m cpu tests/cpu/competition/test_rlvr_policy.py tests/cpu/competition/test_rlvr_model_cache.py
run_phase policy python -m competition.rlvr.policy_probe
exit "$validation_status"
