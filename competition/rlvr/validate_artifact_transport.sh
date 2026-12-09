#!/usr/bin/env bash
# Validate synthetic artifact transport and process cleanup in the Halo image.
set -euo pipefail
umask 077

: "${RLVR_OUTPUT_DIR:?Private artifact output directory is required}"
[[ $RLVR_OUTPUT_DIR == /* && -d $RLVR_OUTPUT_DIR ]]
validation="$RLVR_OUTPUT_DIR/artifact-transport"
mkdir "$validation"

python competition/rlvr/runtime_probe.py
python - <<'PY'
import hashlib
import json
import os
from pathlib import Path

output = Path(os.environ["RLVR_OUTPUT_DIR"])
sentinels = []
for relative in (
    ".cache/artifact-transport-sentinel.txt",
    "artifact-transport/nested/.cache/artifact-transport-sentinel.txt",
):
    path = output / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = f"Synthetic cache exclusion sentinel: {relative}\n".encode()
    with path.open("xb") as stream:
        stream.write(payload)
    sentinels.append({"path": relative, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()})
receipt = {
    "schema": 1,
    "scope": "synthetic artifact transport validation",
    "expected_remote_presence": False,
    "sentinels": sentinels,
}
(output / "artifact-transport/sentinels.json").write_text(json.dumps(receipt, indent=2) + "\n")
PY

uv --no-config pip install --system --no-deps mini-swe-agent==2.4.6
ruff check .
ruff format --check .
pytest -m cpu tests/cpu/conventions
pytest -m cpu tests/cpu/competition
python competition/rlvr/stock_reproduction_cleanup_probes.py \
    --draft competition/rlvr/stock_reproduce.py \
    --output "$validation/stock-cleanup-probes"

python - <<'PY'
import hashlib
import json
import os
from pathlib import Path

output = Path(os.environ["RLVR_OUTPUT_DIR"])
probe_path = "artifact-transport/stock-cleanup-probes/report.json"
probe = json.loads((output / probe_path).read_text())
if (
    probe["passed"] is not True
    or probe["linux_subreaper_validated"] is not True
    or len(probe["cases"]) != 4
    or any(case["passed"] is not True or case["linux_subreaper_exercised"] is not True for case in probe["cases"])
):
    raise RuntimeError("All four Linux process cleanup probes must pass")
receipt = {
    "schema": 1,
    "scope": "synthetic artifact transport and process lifecycle validation",
    "status": "local_checks_passed",
    "remote_cache_exclusion": "pending_final_artifact_inventory",
    "model_score": None,
    "model_training_performed": False,
    "model_evaluation_performed": False,
    "receipts": {
        relative: hashlib.sha256((output / relative).read_bytes()).hexdigest()
        for relative in ("runtime-probe.json", "artifact-transport/sentinels.json", probe_path)
    },
}
(output / "artifact-transport/success.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
PY
