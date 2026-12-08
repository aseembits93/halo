#!/usr/bin/env bash
# Validate only fixed trusted fixtures; generated episode collection remains disabled.
set -euo pipefail

bash competition/rlvr/validate_portable.sh
RLVR_SANDBOX_TESTS=1 bash competition/rlvr/validate_harbor.sh
python -m competition.rlvr.deadline_probe
python -m competition.rlvr.training_probe
bash competition/rlvr/validate_references.sh --smoke-only
