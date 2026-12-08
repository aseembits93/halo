#!/usr/bin/env bash
# Use bootstrap paths by default; an explicit private configuration remains supported.
set -euo pipefail

exec python -m competition.rlvr.job_config training "$@"
