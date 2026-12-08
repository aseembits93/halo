"""Audit candidate filesystem access and lease per-UID ACL restrictions on reviewed objects."""

import argparse
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from competition.rlvr.access_acl import AccessAclLease
from competition.rlvr.candidate_processes import create_candidate_workspace, reserve_candidate_uid, terminate_uid

REPORT_PREFIX = "RLVR_FILESYSTEM_JSON:"
IMAGE_DIRECTORIES = frozenset({"/tmp", "/var/tmp", "/run/lock", "/run/screen", "/usr/local/cuda-13.2/compat"})
RUNTIME_DEVICES = frozenset(
    {"/dev/null", "/dev/zero", "/dev/full", "/dev/random", "/dev/urandom", "/dev/tty", "/dev/pts/ptmx"}
)
NULL_ALIASES = frozenset({"/proc/interrupts", "/proc/kcore", "/proc/keys", "/proc/timer_list", "/proc/latency_stats"})
PSI_FILES = frozenset({"/proc/pressure/cpu", "/proc/pressure/memory", "/proc/pressure/io"})
PROVIDER_SOCKETS = (("/run/nvidia-persistenced/socket", 992, 992), ("/run/nvidia-fabricmanager/socket", 0, 0))


@dataclass(frozen=True)
class Mount:
    root: Path
    path: Path
    device: int
    filesystem: str


def parse_mounts(text):
    """Parse mountinfo including escaped names; malformed or duplicate mount points are refused."""
    mounts = []
    for line in text.splitlines():
        left, right = line.split(" - ", 1)
        fields, tail = left.split(), right.split()
        major, minor = map(int, fields[2].split(":"))
        root, path = (
            Path(re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value)) for value in fields[3:5]
        )
        if not root.is_absolute() or not path.is_absolute() or any(mount.path == path for mount in mounts):
            raise ValueError("Expected absolute unique mount points")
        mounts.append(Mount(root, path, os.makedev(major, minor), tail[0]))
    if not any(mount.path == Path("/") for mount in mounts):
        raise ValueError("Filesystem inventory has no root mount")
    return tuple(mounts)


def covering_mount(path, mounts):
    return max((mount for mount in mounts if path.is_relative_to(mount.path)), key=lambda mount: len(mount.path.parts))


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
            if info.st_uid == os.geteuid() or os.access(path, os.W_OK, effective_ids=True):
                records.append(
                    {
                        "path": str(path),
                        "mode": oct(stat.S_IMODE(info.st_mode)),
                        "uid": info.st_uid,
                        "gid": info.st_gid,
                        "type": stat.S_IFMT(info.st_mode),
                        "device": info.st_dev,
                        "inode": info.st_ino,
                        "rdev": info.st_rdev,
                        "owner_control": info.st_uid == os.geteuid(),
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


def is_special_interface(record, mounts, null_info, mqueue_info=None):
    """Recognize reviewed interfaces whose usable operations are bounded outside filesystem ACLs."""
    path = Path(record["path"])
    if str(path) in NULL_ALIASES:
        return (
            stat.S_ISCHR(null_info.st_mode)
            and null_info.st_rdev == os.makedev(1, 3)
            and record["type"] == stat.S_IFCHR
            and (record.get("device"), record.get("inode"), record.get("rdev"))
            == (null_info.st_dev, null_info.st_ino, null_info.st_rdev)
        )
    if str(path) in PSI_FILES and record["type"] == stat.S_IFREG and record.get("uid") == 0:
        mount = covering_mount(path, mounts)
        return (
            mount.path == Path("/proc")
            and mount.root == Path("/")
            and mount.filesystem == "proc"
            and record.get("device") == mount.device
        )
    if path == Path("/dev/mqueue") and mqueue_info is not None:
        mount = covering_mount(path, mounts)
        return (
            stat.S_ISDIR(mqueue_info.st_mode)
            and bool(mqueue_info.st_mode & stat.S_ISVTX)
            and mqueue_info.st_uid == record.get("uid") == 0
            and record["type"] == stat.S_IFDIR
            and (record.get("device"), record.get("inode"), record.get("rdev"))
            == (mqueue_info.st_dev, mqueue_info.st_ino, mqueue_info.st_rdev)
            and mount.path == path
            and mount.root == Path("/")
            and mount.filesystem == "mqueue"
            and mount.device == mqueue_info.st_dev
        )
    for name, uid, gid in PROVIDER_SOCKETS:
        if str(path) == name:
            mount = covering_mount(path, mounts)
            return (
                record["type"] == stat.S_IFSOCK
                and record.get("uid") == uid
                and record.get("gid") == gid
                and record.get("mode") == "0o777"
                and record.get("owner_control") is False
                and record.get("rdev") == 0
                and isinstance(record.get("inode"), int)
                and record["inode"] > 0
                and mount.path == path
                and mount.root == Path(name.removeprefix("/run"))
                and mount.filesystem == "tmpfs"
                and record.get("device") == mount.device
            )
    return False


def reviewed_restriction(path, info, mounts):
    """Return deny-all or deny-write for a reviewed root-owned object, otherwise None."""
    if info.st_uid != 0:
        return None
    mount = covering_mount(path, mounts)
    if info.st_dev != mount.device:
        return None
    image = mount.path == Path("/") and mount.root == Path("/") and mount.filesystem == "overlay"
    if image:
        if path.is_relative_to("/workspace") and (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
            return False
        if str(path) in IMAGE_DIRECTORIES and stat.S_ISDIR(info.st_mode):
            return False
        if stat.S_ISREG(info.st_mode) and (
            re.fullmatch(r"/tmp/uv-[A-Za-z0-9_.-]+\.lock", str(path))
            or (path.is_relative_to("/tmp/uv_cache") and path.name == ".lock")
        ):
            return False
    if (
        path == Path("/dev/shm")
        and stat.S_ISDIR(info.st_mode)
        and mount.path == path
        and mount.root == Path("/")
        and mount.filesystem == "tmpfs"
    ):
        return False
    if (
        (path == Path("/dev/nvidia-modeset") or re.fullmatch(r"/dev/dri/renderD[0-9]+", str(path)))
        and stat.S_ISCHR(info.st_mode)
        and mount.path == Path("/dev")
        and mount.root == Path("/")
        and mount.filesystem == "tmpfs"
    ):
        return True
    if (
        re.fullmatch(r"/run/nvidia-ctk-hook/[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", str(path))
        and stat.S_ISDIR(info.st_mode)
        and stat.S_IMODE(info.st_mode) == 0o1777
        and info.st_ino == 1
        and mount.path == path
        and mount.root == Path("/")
        and mount.filesystem == "tmpfs"
    ):
        return False
    if path == Path("/tmp/termination-log") and stat.S_ISREG(info.st_mode) and mount.path == path:
        match = re.fullmatch(r"/kubelet/pods/([0-9a-f-]{36})/containers/job/[0-9a-f]+", str(mount.root))
        pods = {
            found[1] for item in mounts if (found := re.match(r"/kubelet/pods/([0-9a-f-]{36})(?:/|$)", str(item.root)))
        }
        if match and pods == {match[1]} and mount.filesystem in {"ext4", "xfs"}:
            return False
    return None


def _require_inventory(report):
    if report["errors"] or any(report["protected_access"].values()):
        raise RuntimeError("Candidate filesystem inspection failed: " + json.dumps(report))


def _require_record_inode(record):
    path = Path(record["path"])
    if not path.is_absolute() or path != path.resolve(strict=True):
        raise RuntimeError("Reviewed filesystem paths must be canonical and contain no symlinks")
    info = path.lstat()
    if (info.st_dev, info.st_ino, info.st_rdev, stat.S_IFMT(info.st_mode)) != (
        record["device"],
        record["inode"],
        record["rdev"],
        record["type"],
    ):
        raise RuntimeError("Filesystem object changed after UID inspection")
    return info


def _record(path, info):
    return {
        "path": str(path),
        "device": info.st_dev,
        "inode": info.st_ino,
        "rdev": info.st_rdev,
        "type": stat.S_IFMT(info.st_mode),
        "uid": info.st_uid,
    }


class FilesystemBoundary:
    def __init__(self, acl, report):
        self.acl, self.report = acl, report

    def restore(self):
        self.acl.restore()


def prepare_filesystem_boundary(uid, workspace, *, protected_roots):
    """Lease reviewed per-UID ACL denials, audit their effect, and return the report plus restoration handle."""
    if os.geteuid() != 0:
        raise RuntimeError("Filesystem boundary preparation requires the root supervisor")
    require_private_roots(protected_roots, workspace)
    mount_text = Path("/proc/self/mountinfo").read_text()
    mounts = parse_mounts(mount_text)
    null_info = Path("/dev/null").stat()
    mqueue = Path("/dev/mqueue")
    mqueue_info = mqueue.lstat() if mqueue.exists() else None
    before = run_uid_inventory(uid, workspace, protected_roots=protected_roots)
    _require_inventory(before)
    records = list(before["writable"])
    denied_devices = (Path("/dev/nvidia-modeset"), *Path("/dev/dri").glob("renderD[0-9]*"))
    for path in denied_devices:
        if path.exists() and not any(row["path"] == str(path) for row in records):
            records.append(_record(path, path.lstat()))
    plan, unexpected = [], []
    for record in records:
        if _is_runtime_device(record) or is_special_interface(record, mounts, null_info, mqueue_info):
            continue
        path = Path(record["path"])
        info = _require_record_inode(record)
        denial = reviewed_restriction(path, info, mounts)
        if denial is None:
            unexpected.append(record)
        else:
            plan.append((path, info, denial))
    if unexpected:
        raise RuntimeError("Candidate filesystem boundary failed: " + json.dumps({"unexpected_writes": unexpected}))
    acl = AccessAclLease(uid)
    try:
        for path, info, deny_all in plan:
            acl.restrict(path, expected_stat=info, deny_all=deny_all)
        report = run_uid_inventory(uid, workspace, protected_roots=protected_roots)
        _require_inventory(report)
        unexpected = [
            record
            for record in report["writable"]
            if not _is_runtime_device(record) and not is_special_interface(record, mounts, null_info, mqueue_info)
        ]
        if unexpected or Path("/proc/self/mountinfo").read_text() != mount_text:
            raise RuntimeError(
                "Filesystem ACL audit found unexpected writes or changed mounts: " + json.dumps(unexpected)
            )
        report.update(
            acl_denials=list(acl.report), writable_objects_before=len(before["writable"]), mountinfo=mount_text
        )
        return FilesystemBoundary(acl, report)
    except BaseException:
        terminate_uid(uid)
        acl.restore()
        raise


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
