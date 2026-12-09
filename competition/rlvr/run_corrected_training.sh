#!/usr/bin/env bash
# Select the separately declared corrected study and its explicit provenance.
set -euo pipefail

exec python -m competition.rlvr.job_config training-corrected "$@"
