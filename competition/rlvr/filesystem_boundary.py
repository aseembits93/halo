"""Inspect filesystem permissions available to an isolated candidate UID."""

import argparse
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

from competition.rlvr.candidate_processes import create_candidate_workspace, reserve_candidate_uid, terminate_uid

REPORT_PREFIX = "RLVR_FILESYSTEM_JSON:"
SHARED_DIRECTORIES = ("/tmp", "/var/tmp", "/run/lock", "/dev/shm", "/dev/mqueue")
RUNTIME_DEVICES = frozenset(
    {"/dev/null", "/dev/zero", "/dev/full", "/dev/random", "/dev/urandom", "/dev/tty", "/dev/pts/ptmx"}
)


def inspect_writable_paths(workspace):
    """Return writable accessible objects outside the workspace, without modifying them."""
    records = []
    errors = []
    visited = 0
    pending = [Path("/")]
    while pending:
        path = pending.pop()
        if path == workspace or (path.parent == Path("/proc") and path.name.isdigit()):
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
        except PermissionError as error:
            if os.access(path, os.X_OK, effective_ids=True):
                errors.append({"path": str(path), "errno": error.errno, "searchable_but_unlistable": True})
        except FileNotFoundError:
            continue
        except OSError as error:
            errors.append({"path": str(path), "errno": error.errno})
    return {"visited": visited, "writable": records, "errors": errors}


def run_uid_inventory(uid, workspace, *, protected_roots=()):
    """Run the read-only inventory after an actual UID drop, including POSIX ACL checks."""
    child = subprocess.run(
        [sys.executable, "-m", "competition.rlvr.filesystem_boundary", "--worker"],
        input=json.dumps(
            {"uid": uid, "workspace": str(workspace), "protected_roots": [str(path) for path in protected_roots]}
        ),
        text=True,
        capture_output=True,
        check=True,
        timeout=120,
        env={"PATH": os.environ["PATH"], "PYTHONPATH": str(Path(__file__).resolve().parents[2])},
    )
    reports = [
        line.removeprefix(REPORT_PREFIX) for line in child.stdout.splitlines() if line.startswith(REPORT_PREFIX)
    ]
    if len(reports) != 1:
        raise RuntimeError("The filesystem worker did not return exactly one framed report")
    return json.loads(reports[0])


def require_private_roots(protected_roots, workspace):
    """Require every hidden root to sit beneath root-owned mode-0700 protection."""
    for path in protected_roots:
        path = Path(path)
        if not path.is_absolute() or path != path.resolve() or not path.is_dir():
            raise ValueError("Protected roots must be existing canonical absolute directories")
        if workspace.is_relative_to(path) or path.is_relative_to(workspace):
            raise ValueError("Protected roots and the candidate workspace must be disjoint")
        if not any(
            ancestor.stat().st_uid == 0 and stat.S_IMODE(ancestor.stat().st_mode) == 0o700
            for ancestor in (path, *path.parents)
        ):
            raise RuntimeError(f"Protected root {path} requires a root-owned mode-0700 ancestor")


def _is_runtime_device(record):
    path = record["path"]
    return record["type"] == stat.S_IFCHR and (
        path in RUNTIME_DEVICES
        or re.fullmatch(r"/dev/(?:nvidia(?:[0-9]+|ctl|-uvm|-uvm-tools)|nvidia-caps/nvidia-cap[0-9]+)", path)
    )


def prepare_filesystem_boundary(uid, workspace, *, protected_roots):
    """Close known shared-directory writes and refuse every unaccounted writable object."""
    if os.geteuid() != 0:
        raise RuntimeError("Filesystem boundary preparation requires the root supervisor")
    require_private_roots(protected_roots, workspace)
    changed = []
    for name in SHARED_DIRECTORIES:
        path = Path(name)
        if not path.exists():
            continue
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            info = os.fstat(descriptor)
            if info.st_uid != 0:
                raise RuntimeError(f"Shared directory {path} is not owned by the supervisor")
            mode = stat.S_IMODE(info.st_mode)
            if mode & 0o022:
                os.fchmod(descriptor, mode & ~0o022)
                changed.append({"path": name, "before": oct(mode), "after": oct(mode & ~0o022)})
        finally:
            os.close(descriptor)
    report = run_uid_inventory(uid, workspace, protected_roots=protected_roots)
    unexpected = [record for record in report["writable"] if not _is_runtime_device(record)]
    if report["errors"] or unexpected or any(report["protected_access"].values()):
        raise RuntimeError(
            "Candidate filesystem boundary failed: "
            + json.dumps(
                {
                    "errors": report["errors"],
                    "unexpected_writes": unexpected,
                    "protected_access": report["protected_access"],
                }
            )
        )
    report["shared_directory_modes"] = changed
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        request = json.load(sys.stdin)
        os.setgroups([])
        os.setresgid(request["uid"], request["uid"], request["uid"])
        os.setresuid(request["uid"], request["uid"], request["uid"])
        report = inspect_writable_paths(Path(request["workspace"]))
        report["protected_access"] = {
            path: os.access(path, os.R_OK | os.X_OK, effective_ids=True) for path in request.get("protected_roots", ())
        }
        sys.stdout.write(REPORT_PREFIX + json.dumps(report) + "\n")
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
            report = run_uid_inventory(uid, workspace)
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
