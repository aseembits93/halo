#!/usr/bin/env bash
# Validate complete anonymous scores for the base and one immutable public adapter.
set -euo pipefail
umask 077

fail() { printf '%s\n' "$*" >&2; exit 1; }
[[ $# == 1 && $1 =~ ^[0-9a-f]{40}$ ]] || fail 'Supply the actual public adapter commit: exactly 40 lowercase hex characters.'
adapter_revision=$1
[[ -n ${adapter_revision//${adapter_revision:0:1}/} ]] || fail 'Repeated-character placeholder revisions are not accepted.'
[[ $(uname -s) == Linux && $EUID == 0 ]] || fail 'Run as root in the fresh pinned Halo 1.3.0 Hopper image.'
: "${HF_HOME:?Use the existing private job scratch convention}"
: "${RLVR_OUTPUT_DIR:?Use the existing private HF bootstrap output directory}"
scratch=$(dirname -- "$HF_HOME")
[[ $scratch == /* && $scratch == "$(realpath -e -- "$scratch")" ]] || fail 'Scratch must be an existing canonical absolute directory.'
[[ $RLVR_OUTPUT_DIR == /* && $RLVR_OUTPUT_DIR == "$(realpath -e -- "$RLVR_OUTPUT_DIR")" ]] || fail 'Output must be an existing canonical absolute directory.'
[[ $(stat -c '%u:%a' -- "$scratch") == 0:700 && $(stat -c '%u:%a' -- "$RLVR_OUTPUT_DIR") == 0:700 ]] || fail 'Scratch and job outputs must be root-owned mode 0700.'
run_id=$(basename -- "$RLVR_OUTPUT_DIR")
[[ $run_id =~ ^[0-9a-f]{32}$ ]] || fail 'Use the bootstrap reservation directory.'
[[ -f competition/rlvr/public_score.py && -f competition/rlvr/eval_plan.json ]] || fail 'Run from the reviewed source checkout.'

validation="$RLVR_OUTPUT_DIR/public-scoring-validation"
runtime="$scratch/public-score-runtime-$run_id"
control="$scratch/public-score-control-$run_id"
public_target="/tmp/halo-score-opencv-$run_id"
for path in "$validation" "$runtime" "$control" "$public_target"; do
    [[ ! -e $path && ! -L $path ]] || fail "Refuse reusing an existing path: $path"
done
[[ $runtime != "$RLVR_OUTPUT_DIR"/* && $control != "$RLVR_OUTPUT_DIR"/* ]] || fail 'Runtime and model caches must remain outside uploaded outputs.'
mkdir -m 700 -- "$validation" "$control"
cp -- "${BASH_SOURCE[0]}" "$validation/wrapper.sh.txt"
evidence="$validation/receipts"
mkdir -m 700 -- "$evidence"
active_pid=''
phase=preflight
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_TOKEN_PATH HF_ENDPOINT

capture_file() {
    local source=$1 relative=$2 size digest retained kept_digest
    [[ -e $source ]] || return 0
    [[ -f $source && ! -L $source ]] || return 1
    size=$(stat -c '%s' -- "$source") || return
    digest=$(sha256sum -- "$source") || return
    digest=${digest%% *}
    mkdir -p -- "$(dirname -- "$evidence/$relative")" || return
    if [[ $source == *.log ]]; then
        tail -c 524288 -- "$source" > "$evidence/$relative" || return
    else
        (( size <= 4 * 1024 * 1024 )) || return 1
        cp -- "$source" "$evidence/$relative" || return
    fi
    [[ $(stat -c '%s' -- "$source") == "$size" ]] || return 1
    retained=$(stat -c '%s' -- "$evidence/$relative") || return
    kept_digest=$(sha256sum -- "$evidence/$relative") || return
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$relative" "$size" "$digest" "$retained" "${kept_digest%% *}" "$((size - retained))" >> "$evidence/inventory.tsv" || return
}

preserve_receipts() {
    local path name
    printf 'file\toriginal_bytes\toriginal_sha256\tretained_bytes\tretained_sha256\ttruncated_prefix_bytes\n' > "$evidence/inventory.tsv" || return
    for name in runtime.json incomplete.json provision/reference-runtime.json provision/reference-install.json provision/public-opencv-install.json; do
        capture_file "$runtime/$name" "runtime/$name" || return
    done
    capture_file "$runtime/references/runtime-manifest.json" 'reference-target/runtime-manifest.json' || return
    capture_file "$public_target/runtime-manifest.json" 'public-target/runtime-manifest.json' || return
    capture_file 'competition/rlvr/harbor-requirements.txt' 'harbor/requirements.txt' || return
    shopt -s nullglob
    for path in "$runtime"/provision/*.log "$runtime"/requests/*/{download.json,public-model.json,score.json,download.log}; do
        capture_file "$path" "runtime/${path#"$runtime"/}" || return
    done
    for path in "$control"/*.log; do
        capture_file "$path" "commands/$(basename -- "$path")" || return
    done
    # Record installed Harbor metadata without importing its isolated packages.
    python - "$runtime/harbor" "$control/harbor-distributions.json" <<'PY' || return
import importlib.metadata
import json
import sys
from pathlib import Path

target, output = map(Path, sys.argv[1:])
rows = sorted(
    ({"name": item.metadata["Name"], "version": item.version}
     for item in importlib.metadata.distributions(path=[str(target)])),
    key=lambda item: item["name"].lower(),
) if target.is_dir() else []
output.write_text(json.dumps({"target": str(target), "distributions": rows}, indent=2) + "\n")
PY
    capture_file "$control/harbor-distributions.json" 'harbor/distributions.json' || return
}

finish() {
    local code=$? receipt_code=0
    trap - EXIT INT TERM
    preserve_receipts || receipt_code=$?
    if (( receipt_code != 0 )); then
        printf 'Receipt preservation failed with exit %s.\n' "$receipt_code" >&2
        (( code != 0 )) || code=1
    fi
    printf '{"exit_code":%s,"last_phase":"%s","receipt_exit_code":%s}\n' "$code" "$phase" "$receipt_code" > "$validation/wrapper-status.json"
    exit "$code"
}
stop() {
    trap '' INT TERM
    if [[ -n $active_pid ]]; then
        kill -TERM "$active_pid" 2>/dev/null || true
        wait "$active_pid" || true
    fi
    exit "$1"
}
trap finish EXIT
trap 'stop 130' INT
trap 'stop 143' TERM

run_phase() {
    local code
    phase=$1
    shift
    printf 'Starting public scoring validation phase: %s\n' "$phase"
    "$@" > "$control/$phase.log" 2>&1 &
    active_pid=$!
    code=0
    wait "$active_pid" || code=$?
    active_pid=''
    preserve_receipts
    return "$code"
}
require_complete() {
    python - "$validation/$1" "$1" <<'PY'
import json
import sys
from pathlib import Path

output = Path(sys.argv[1])
summary = json.loads((output / "summary.json").read_text())
if ((output / "incomplete.json").exists() or summary.get("status") != "complete"
        or summary.get("mode") != "single-model" or summary.get("policy") != sys.argv[2]
        or summary.get("episodes") != 6):
    raise SystemExit("Require all six completed original-task trials before proceeding")
PY
}

printf '%s\n' "$adapter_revision" > "$validation/adapter-revision.txt"
run_phase preflight python -m competition.rlvr.runtime_probe --scratch "$scratch" --output "$validation/runtime-probe.json"
run_phase provision python -m competition.rlvr.public_score provision --runtime-root "$runtime" --public-python-target "$public_target"
run_phase base python -m competition.rlvr.public_score score --runtime "$runtime/runtime.json" --model base --output "$validation/base"
require_complete base
run_phase trained python -m competition.rlvr.public_score score --runtime "$runtime/runtime.json" --model codecodes123/halo-cuda-first-action-qwen2.5-coder-7b --revision "$adapter_revision" --output "$validation/trained"
require_complete trained
phase=complete
