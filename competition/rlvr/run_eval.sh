#!/usr/bin/env bash
# Use bootstrap paths by default; private downloads belong to the outer bootstrap.
set -euo pipefail

exec python -m competition.rlvr.job_config eval "$@"
