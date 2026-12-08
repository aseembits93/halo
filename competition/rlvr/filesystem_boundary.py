"""Inspect filesystem permissions available to an isolated candidate UID."""

import argparse
import json
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

from competition.rlvr.sandbox import create_candidate_workspace, reserve_candidate_uid, terminate_uid


def inspect_writable_paths(workspace):
    """Return writable accessible objects outside the workspace, without modifying them."""
    records = []
    errors = []
    visited = 0
    pending = [Path("/")]
    while pending:
        path = pending.pop()
        if path == workspace or path in (Path("/proc"), Path("/sys")):
            continue
        try:
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                continue
            visited += 1
            if os.access(path, os.W_OK, effective_ids=True):
                records.append(
                    {
                        "path": str(path),
                        "mode": oct(stat.S_IMODE(info.st_mode)),
                        "uid": info.st_uid,
                        "gid": info.st_gid,
                        "type": stat.S_IFMT(info.st_mode),
                        "device": info.st_dev,
                        "inode": info.st_ino,
                    }
                )
            if stat.S_ISDIR(info.st_mode):
                pending.extend(path.iterdir())
        except PermissionError:
            continue
        except FileNotFoundError:
            continue
        except OSError as error:
            errors.append({"path": str(path), "errno": error.errno})
    return {"visited": visited, "writable": records, "errors": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        request = json.load(sys.stdin)
        os.setgroups([])
        os.setresgid(request["uid"], request["uid"], request["uid"])
        os.setresuid(request["uid"], request["uid"], request["uid"])
        sys.stdout.write(json.dumps(inspect_writable_paths(Path(request["workspace"]))) + "\n")
        return
    if os.geteuid() != 0:
        raise RuntimeError("The filesystem diagnostic requires a root supervisor")
    uid = reserve_candidate_uid()
    with tempfile.TemporaryDirectory(prefix="halo-filesystem-diagnostic-", dir="/tmp") as temporary:
        parent = Path(temporary)
        parent.chmod(0o755)
        workspace = parent / "candidate"
        create_candidate_workspace(workspace, uid)
        try:
            child = subprocess.run(
                [sys.executable, "-m", "competition.rlvr.filesystem_boundary", "--worker"],
                input=json.dumps({"uid": uid, "workspace": str(workspace)}),
                text=True,
                capture_output=True,
                check=True,
                timeout=120,
                env={"PATH": os.environ["PATH"], "PYTHONPATH": str(Path(__file__).resolve().parents[2])},
            )
            report = json.loads(child.stdout)
        finally:
            terminate_uid(uid)
    report["mountinfo"] = Path("/proc/self/mountinfo").read_text()
    report["inspection_only"] = True
    output = Path(os.environ["RLVR_OUTPUT_DIR"]) / "filesystem-diagnostic.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    sys.stdout.write(
        json.dumps({"filesystem_objects_inspected": report["visited"], "writable_objects": len(report["writable"])})
        + "\n"
    )


if __name__ == "__main__":
    main()
