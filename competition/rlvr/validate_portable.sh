#!/usr/bin/env bash
# Trusted filesystem/socket/IPC probes only; no model or submitted code execution.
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
run_phase filesystem python -m competition.rlvr.filesystem_boundary
run_phase lint ruff check .
run_phase conventions pytest -m cpu tests/cpu/conventions/test_references_resolve.py tests/cpu/conventions/test_test_conventions.py
run_phase cpu pytest -m cpu tests/cpu/competition
run_phase seccomp env RLVR_SECCOMP_TESTS=1 pytest -m cpu tests/cpu/competition/test_rlvr_seccomp.py tests/cpu/competition/test_cuda_ipc_probe.py
run_phase cuda-ipc python -m competition.rlvr.cuda_ipc_probe
run_phase portable env RLVR_PORTABLE_TESTS=1 pytest -m cpu tests/cpu/competition/test_rlvr_portable.py
if [ "$validation_status" -eq 0 ]; then
    run_phase mini-sandbox env RLVR_SANDBOX_TESTS=1 pytest -m cpu tests/cpu/competition/test_rlvr_sandbox.py
fi
exit "$validation_status"
