#!/usr/bin/env bash
# Validate only fixed trusted fixtures; generated episode collection remains disabled.
set -euo pipefail

bash competition/rlvr/validate_portable.sh
python -m competition.rlvr.training_probe
bash competition/rlvr/validate_references.sh --smoke-only
