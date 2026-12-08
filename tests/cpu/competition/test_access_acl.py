"""Effective permission preservation, exact inode restoration, and reviewed mount boundaries."""

import json
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from competition.rlvr import access_acl, filesystem_boundary
from competition.rlvr.candidate_processes import reserve_candidate_uid


def rights(text, uid, groups=()):
    return access_acl.effective_permissions(
        access_acl.parse_acl(text), owner_uid=0, owner_gid=42, uid=uid, groups=groups
    )


def test_expanded_mask_never_exposes_previously_masked_permissions():
    original = "user::rwx\nuser:200:rwx\ngroup::rwx\ngroup:300:rwx\nmask::--x\nother::rw-\n"
    restricted = access_acl.restricted_acl(original, owner_uid=0, owner_gid=42, uid=123456)
    entries = access_acl.parse_acl(restricted)
    assert entries["mask", None] == 5
    assert entries["user", 200] == entries["group", None] == entries["group", 300] == 1
    assert rights(original, 123456) == 6 and rights(restricted, 123456) == 4
    for uid, groups, expected in [(0, (), 7), (200, (), 1), (999, (42,), 1), (999, (300,), 1), (999, (), 6)]:
        assert rights(original, uid, groups) == rights(restricted, uid, groups) == expected


@pytest.mark.parametrize("mask", range(8))
@pytest.mark.parametrize("other", range(8))
def test_all_masks_preserve_every_unrelated_principal(mask, other):
    def permission(value):
        return "".join(letter if value & bit else "-" for bit, letter in ((4, "r"), (2, "w"), (1, "x")))

    original = (
        "user::rwx\nuser:200:rw-\nuser:201:r-x\ngroup::rwx\ngroup:300:rw-\ngroup:301:--x\n"
        f"mask::{permission(mask)}\nother::{permission(other)}\n"
    )
    restricted = access_acl.restricted_acl(original, owner_uid=0, owner_gid=42, uid=123456)
    assert rights(restricted, 123456) == other & 5
    for uid in (0, 200, 201, 999):
        for groups in ((), (42,), (300,), (301,), (42, 300, 301)):
            assert rights(restricted, uid, groups) == rights(original, uid, groups)


def test_named_lease_group_membership_and_deny_all():
    original = "user::rw-\ngroup::rwx\ngroup:123456:r--\nmask::rwx\nother::---\n"
    restricted = access_acl.restricted_acl(original, owner_uid=0, owner_gid=123456, uid=123456)
    assert access_acl.parse_acl(restricted)["user", 123456] == 5
    denied = access_acl.restricted_acl(original, owner_uid=0, owner_gid=123456, uid=123456, deny_all=True)
    assert access_acl.parse_acl(denied)["user", 123456] == 0
    assert access_acl.parse_acl(denied)["group", None] == 7


def test_invalid_numeric_acl_is_refused():
    for text in ("user:someone:rwx", "user::rwx\ngroup::rwx", "user::rwx\ngroup::rwx\nother::rwx\nother::---"):
        with pytest.raises(ValueError):
            access_acl.parse_acl(text)


def _kernel_rights(path, uid, gid):
    code = (
        "import json,os,sys; os.setgroups([]); "
        "os.setresgid(int(sys.argv[3]),int(sys.argv[3]),int(sys.argv[3])); "
        "os.setresuid(int(sys.argv[2]),int(sys.argv[2]),int(sys.argv[2])); "
        "print(json.dumps(sum(bit for bit in (4,2,1) if os.access(sys.argv[1],bit,effective_ids=True))))"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(path), str(uid), str(gid)],
        check=True,
        text=True,
        capture_output=True,
        timeout=10,
        env={"PATH": "/usr/bin:/bin"},
    )
    return json.loads(result.stdout)


@pytest.mark.skipif(sys.platform != "linux" or os.geteuid() != 0, reason="Root Linux libacl integration")
def test_kernel_acl_preserves_effective_rights_and_exactly_restores(monkeypatch):
    target_uid, named_uid, group_uid, other_uid = (reserve_candidate_uid() for _ in range(4))
    library = access_acl.AccessAclLibrary()
    lease = access_acl.AccessAclLease(target_uid, library=library)
    with tempfile.TemporaryDirectory(prefix="halo-acl-test-", dir="/tmp") as temporary:
        root = Path(temporary)
        root.chmod(0o755)
        path = root / "file"
        path.write_text("fixed ACL probe")
        descriptor = os.open(path, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            original = f"user::rwx\nuser:{named_uid}:rwx\ngroup::rwx\ngroup:{group_uid}:rwx\nmask::--x\nother::rw-\n"
            library.write(descriptor, original)
            original = library.read(descriptor)
            principals = [(named_uid, named_uid), (other_uid, group_uid), (other_uid, other_uid)]
            before = [_kernel_rights(path, uid, gid) for uid, gid in principals]
            assert before == [1, 1, 6] and _kernel_rights(path, target_uid, target_uid) == 6
            lease.restrict(path, expected_stat=path.stat())
            assert [_kernel_rights(path, uid, gid) for uid, gid in principals] == before
            assert _kernel_rights(path, target_uid, target_uid) == 4
            monkeypatch.setattr(access_acl, "uid_processes", lambda uid: [(123, 0)])
            with pytest.raises(RuntimeError, match="complete candidate UID cleanup"):
                lease.restore()
            monkeypatch.setattr(access_acl, "uid_processes", lambda uid: [])
            lease.restore()
            assert library.read(descriptor) == original
            assert _kernel_rights(path, target_uid, target_uid) == 6
            assert not lease.entries
        finally:
            monkeypatch.setattr(access_acl, "uid_processes", lambda uid: [])
            lease.restore()
            os.close(descriptor)


@pytest.mark.skipif(sys.platform != "linux" or os.geteuid() != 0, reason="Root Linux libacl integration")
def test_acl_restore_uses_pinned_inode_after_path_replacement(tmp_path):
    path = tmp_path / "file"
    path.write_text("original")
    path.chmod(0o666)
    lease = access_acl.AccessAclLease(reserve_candidate_uid())
    original = path.stat()
    lease.restrict(path, expected_stat=original)
    moved = tmp_path / "moved"
    path.rename(moved)
    path.write_text("replacement")
    path.chmod(0o640)
    lease.restore()
    assert stat.S_IMODE(moved.stat().st_mode) == 0o666
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
    with pytest.raises(RuntimeError, match="changed its inode"):
        lease.restrict(path, expected_stat=original)


@pytest.mark.skipif(sys.platform != "linux" or os.geteuid() != 0, reason="Root Linux inode pinning")
def test_unsupported_acl_is_not_retried_or_replaced_with_chmod(tmp_path):
    original = "user::rw-\ngroup::rw-\nother::rw-\n"
    calls = []

    def unsupported(descriptor, text):
        calls.append(text)
        raise OSError(95, "Operation not supported")

    library = SimpleNamespace(read=lambda descriptor: original, write=unsupported)
    path = tmp_path / "file"
    path.write_text("unchanged")
    path.chmod(0o666)
    lease = access_acl.AccessAclLease(reserve_candidate_uid(), library=library)
    with pytest.raises(OSError, match="Cannot restrict reviewed access ACL"):
        lease.restrict(path, expected_stat=path.stat())
    lease.restore()
    assert len(calls) == 1 and not lease.entries
    assert stat.S_IMODE(path.stat().st_mode) == 0o666


def _info(mode, device=1, uid=0, inode=1):
    return SimpleNamespace(st_uid=uid, st_mode=mode, st_dev=device, st_ino=inode)


def test_reviewed_paths_refuse_unexpected_mounts_types_and_owners():
    image = filesystem_boundary.Mount(Path("/"), Path("/"), 1, "overlay")
    regular, directory = _info(stat.S_IFREG | 0o666), _info(stat.S_IFDIR | 0o1777)
    for path, info in [("/workspace/tutorial.py", regular), ("/run/screen", directory), ("/tmp/uv-a.lock", regular)]:
        assert filesystem_boundary.reviewed_restriction(Path(path), info, (image,)) is False
    for path, info in [
        ("/unreviewed/file", regular),
        ("/run/screen", regular),
        ("/tmp/uv-a.lock", _info(stat.S_IFREG, uid=9)),
    ]:
        assert filesystem_boundary.reviewed_restriction(Path(path), info, (image,)) is None
    host = filesystem_boundary.Mount(Path("/host-workspace"), Path("/workspace"), 1, "ext4")
    assert filesystem_boundary.reviewed_restriction(Path("/workspace/tutorial.py"), regular, (image, host)) is None


def test_termination_log_requires_this_jobs_single_pod_bind():
    pod = "01234567-89ab-cdef-0123-456789abcdef"
    mount = filesystem_boundary.Mount(
        Path(f"/kubelet/pods/{pod}/containers/job/abcdef"), Path("/tmp/termination-log"), 1, "ext4"
    )
    assert filesystem_boundary.reviewed_restriction(mount.path, _info(stat.S_IFREG), (mount,)) is False
    other = filesystem_boundary.Mount(
        Path("/kubelet/pods/11234567-89ab-cdef-0123-456789abcdef/etc-hosts"), Path("/etc/hosts"), 2, "ext4"
    )
    assert filesystem_boundary.reviewed_restriction(mount.path, _info(stat.S_IFREG), (mount, other)) is None
    wrong = filesystem_boundary.Mount(Path(f"/kubelet/pods/{pod}/containers/other/abcdef"), mount.path, 1, "ext4")
    assert filesystem_boundary.reviewed_restriction(mount.path, _info(stat.S_IFREG), (wrong,)) is None


@pytest.mark.parametrize("name", ["/dev/nvidia-modeset", "/dev/dri/renderD135"])
def test_graphics_restriction_requires_a_tmpfs_node_not_a_device_bind(name):
    mount = filesystem_boundary.Mount(Path("/"), Path("/dev"), 1, "tmpfs")
    path = Path(name)
    assert filesystem_boundary.reviewed_restriction(path, _info(stat.S_IFCHR), (mount,)) is True
    assert not filesystem_boundary._is_runtime_device({"path": name, "type": stat.S_IFCHR})
    for info in (_info(stat.S_IFREG), _info(stat.S_IFCHR, uid=9), _info(stat.S_IFCHR, device=99)):
        assert filesystem_boundary.reviewed_restriction(path, info, (mount,)) is None
    bound = filesystem_boundary.Mount(Path(name.removeprefix("/dev")), path, 1, "tmpfs")
    assert filesystem_boundary.reviewed_restriction(path, _info(stat.S_IFCHR), (mount, bound)) is None
    for name in ("/dev/dri/card0", "/dev/dri/renderD135extra", "/other/renderD135"):
        image = filesystem_boundary.Mount(Path("/"), Path("/"), 1, "overlay")
        assert filesystem_boundary.reviewed_restriction(Path(name), _info(stat.S_IFCHR), (image, mount, bound)) is None


def test_ctk_directory_requires_the_exact_root_owned_tmpfs_root():
    path = Path("/run/nvidia-ctk-hook/9d327e6c-d123-4791-9a6a-28174109a16c")
    mount = filesystem_boundary.Mount(Path("/"), path, 1, "tmpfs")
    directory = _info(stat.S_IFDIR | 0o1777)
    assert filesystem_boundary.reviewed_restriction(path, directory, (mount,)) is False
    for info in (
        _info(stat.S_IFREG | 0o1777),
        _info(stat.S_IFDIR | 0o777),
        _info(stat.S_IFDIR | 0o1777, uid=9),
        _info(stat.S_IFDIR | 0o1777, device=99),
        _info(stat.S_IFDIR | 0o1777, inode=2),
    ):
        assert filesystem_boundary.reviewed_restriction(path, info, (mount,)) is None
    for other in (
        filesystem_boundary.Mount(Path("/host-directory"), path, 1, "tmpfs"),
        filesystem_boundary.Mount(Path("/"), path.parent, 1, "tmpfs"),
        filesystem_boundary.Mount(Path("/"), path, 1, "ext4"),
    ):
        assert filesystem_boundary.reviewed_restriction(path, directory, (other,)) is None
    for other_path in (path / "child", path.with_name("not-a-uuid")):
        other = filesystem_boundary.Mount(Path("/"), other_path, 1, "tmpfs")
        assert filesystem_boundary.reviewed_restriction(other_path, directory, (other,)) is None


@pytest.mark.parametrize("path", sorted(filesystem_boundary.NULL_ALIASES))
def test_null_aliases_require_the_exact_device_inode_and_rdev(path):
    null = SimpleNamespace(st_mode=stat.S_IFCHR, st_dev=1, st_ino=5, st_rdev=os.makedev(1, 3))
    row = {"path": path, "type": stat.S_IFCHR, "device": 1, "inode": 5, "rdev": null.st_rdev}
    assert filesystem_boundary.is_special_interface(row, (), null)
    for key in ("device", "inode", "rdev"):
        assert not filesystem_boundary.is_special_interface({**row, key: 999}, (), null)
    assert not filesystem_boundary.is_special_interface({**row, "type": stat.S_IFREG}, (), null)
    assert not filesystem_boundary.is_special_interface({**row, "path": "/proc/unreviewed"}, (), null)


@pytest.mark.parametrize("path,uid,gid", filesystem_boundary.PROVIDER_SOCKETS)
def test_provider_socket_exception_binds_exact_record_and_mount(path, uid, gid):
    null = SimpleNamespace(st_mode=stat.S_IFCHR)
    mount = filesystem_boundary.Mount(Path(path.removeprefix("/run")), Path(path), 2, "tmpfs")
    row = {
        "path": path,
        "type": stat.S_IFSOCK,
        "mode": "0o777",
        "uid": uid,
        "gid": gid,
        "device": 2,
        "inode": 10,
        "rdev": 0,
        "owner_control": False,
    }
    assert filesystem_boundary.is_special_interface(row, (mount,), null)
    for key, wrong in (
        ("path", "/run/another-provider/socket"),
        ("type", stat.S_IFREG),
        ("mode", "0o666"),
        ("uid", 123456),
        ("gid", 123456),
        ("device", 99),
        ("inode", 0),
        ("rdev", 99),
        ("owner_control", True),
    ):
        assert not filesystem_boundary.is_special_interface({**row, key: wrong}, (mount,), null)
    for other in (
        filesystem_boundary.Mount(Path("/"), mount.path, 2, "tmpfs"),
        filesystem_boundary.Mount(mount.root, mount.path.parent, 2, "tmpfs"),
        filesystem_boundary.Mount(mount.root, mount.path, 2, "ext4"),
    ):
        assert not filesystem_boundary.is_special_interface(row, (other,), null)


def test_psi_allowance_requires_an_exact_root_procfs_interface():
    null = SimpleNamespace(st_mode=stat.S_IFCHR)
    mount = filesystem_boundary.Mount(Path("/"), Path("/proc"), 2, "proc")
    row = {"path": "/proc/pressure/cpu", "type": stat.S_IFREG, "uid": 0, "device": 2}
    assert filesystem_boundary.is_special_interface(row, (mount,), null)
    assert not filesystem_boundary.is_special_interface({**row, "path": "/proc/pressure/custom"}, (mount,), null)
    bind = filesystem_boundary.Mount(Path("/pressure/cpu"), Path(row["path"]), 2, "proc")
    assert not filesystem_boundary.is_special_interface(row, (mount, bind), null)
    assert not filesystem_boundary.is_special_interface({**row, "device": 99}, (mount,), null)


def test_mqueue_exception_requires_exact_root_owned_sticky_mount():
    null = SimpleNamespace(st_mode=stat.S_IFCHR)
    info = SimpleNamespace(st_mode=stat.S_IFDIR | 0o1777, st_uid=0, st_dev=4, st_ino=8, st_rdev=0)
    mount = filesystem_boundary.Mount(Path("/"), Path("/dev/mqueue"), 4, "mqueue")
    row = {"path": "/dev/mqueue", "type": stat.S_IFDIR, "uid": 0, "device": 4, "inode": 8, "rdev": 0}
    assert filesystem_boundary.is_special_interface(row, (mount,), null, info)
    assert not filesystem_boundary.is_special_interface({**row, "inode": 9}, (mount,), null, info)
    assert not filesystem_boundary.is_special_interface({**row, "path": "/dev/mqueue/existing"}, (mount,), null, info)
    info.st_mode = stat.S_IFDIR | 0o777
    assert not filesystem_boundary.is_special_interface(row, (mount,), null, info)


def test_candidate_owned_objects_cannot_hide_behind_current_readonly_mode(monkeypatch):
    monkeypatch.setattr(filesystem_boundary.os, "geteuid", lambda: 123456)
    monkeypatch.setattr(filesystem_boundary.os, "access", lambda *args, **kwargs: False)

    def metadata(path):
        return SimpleNamespace(
            st_mode=stat.S_IFDIR | 0o755 if path == Path("/") else stat.S_IFREG,
            st_uid=0 if path == Path("/") else 123456,
            st_gid=0,
            st_dev=1,
            st_ino=1,
            st_rdev=0,
        )

    monkeypatch.setattr(filesystem_boundary.Path, "lstat", metadata)
    monkeypatch.setattr(filesystem_boundary.Path, "iterdir", lambda path: iter([Path("/owned")]))
    report = filesystem_boundary.inspect_writable_paths(Path("/candidate"))
    assert [row["path"] for row in report["writable"]] == ["/owned"]
    assert report["writable"][0]["owner_control"] is True


def test_failed_post_acl_audit_cleans_uid_before_restoration(monkeypatch, tmp_path):
    events = []
    row = {"path": "/tmp/uv-example.lock", "type": stat.S_IFREG, "device": 1, "inode": 12, "rdev": 0, "uid": 0}
    inventory = {"writable": [row], "errors": [], "protected_access": {"/private": False}}
    image = filesystem_boundary.Mount(Path("/"), Path("/"), 1, "overlay")

    class Lease:
        report = []

        def __init__(self, uid):
            assert uid == 123456

        def restrict(self, path, **kwargs):
            events.append("restrict")

        def restore(self):
            assert events[-1] == "terminate"
            events.append("restore")

    monkeypatch.setattr(filesystem_boundary.os, "geteuid", lambda: 0)
    monkeypatch.setattr(filesystem_boundary.Path, "read_text", lambda path: "frozen mounts")
    monkeypatch.setattr(filesystem_boundary.Path, "exists", lambda path: False)
    monkeypatch.setattr(filesystem_boundary, "require_private_roots", lambda *args: None)
    monkeypatch.setattr(filesystem_boundary, "parse_mounts", lambda text: (image,))
    monkeypatch.setattr(filesystem_boundary, "run_uid_inventory", lambda *args, **kwargs: inventory)
    monkeypatch.setattr(filesystem_boundary, "_require_record_inode", lambda record: _info(stat.S_IFREG))
    monkeypatch.setattr(filesystem_boundary, "AccessAclLease", Lease)
    monkeypatch.setattr(filesystem_boundary, "terminate_uid", lambda uid: events.append("terminate"))
    with pytest.raises(RuntimeError, match="ACL audit"):
        filesystem_boundary.prepare_filesystem_boundary(123456, tmp_path, protected_roots=(Path("/private"),))
    assert events == ["restrict", "terminate", "restore"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
