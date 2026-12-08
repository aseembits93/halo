"""Atomic supervisor-owned JSON reports."""

import json
import os
import tempfile
from pathlib import Path


def write_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic replacement avoids following a candidate-created output symlink.
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".dsbench-", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    os.chmod(temporary, 0o644)
    os.replace(temporary, path)
