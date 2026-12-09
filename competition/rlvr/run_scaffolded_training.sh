#!/usr/bin/env bash
# Select the separately declared scaffolded study and a fresh bootstrap output directory.
set -euo pipefail

exec python -m competition.rlvr.job_config training-scaffolded "$@"
