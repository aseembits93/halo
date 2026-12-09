#!/usr/bin/env bash
# Retain the original evaluation protocol and select the scaffolded study's provenance explicitly.
set -euo pipefail

exec python -m competition.rlvr.job_config eval-scaffolded "$@"
