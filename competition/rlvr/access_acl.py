"""Pinned per-UID POSIX ACL restrictions that preserve every other principal's effective rights."""

import ctypes
import ctypes.util
import hashlib
import os
import re
import stat
from pathlib import Path

from competition.rlvr.candidate_processes import uid_processes

ACL_TYPE_ACCESS = 0x8000
TEXT_NUMERIC_IDS = 0x08


def parse_acl(text):
    """Parse numeric access ACL entries, rejecting duplicate or unsupported entries."""
    entries = {}
    for line in text.strip().splitlines():
        match = re.fullmatch(r"(user|group|mask|other):(\d*):([r-][w-][x-])", line)
        if not match:
            raise ValueError("Expected a numeric POSIX access ACL")
        tag, qualifier, permissions = match.groups()
        key = tag, int(qualifier) if qualifier else None
        if key in entries or (qualifier and tag not in {"user", "group"}):
            raise ValueError("Duplicate or invalid ACL entry")
        entries[key] = sum(bit for bit, character in zip((4, 2, 1), permissions, strict=True) if character != "-")
    if not {("user", None), ("group", None), ("other", None)} <= entries.keys():
        raise ValueError("Access ACL lacks its owner, group, or other entry")
    if any(qualifier is not None for _, qualifier in entries) and ("mask", None) not in entries:
        raise ValueError("Named ACL entries require an explicit mask")
    return entries


def effective_permissions(entries, *, owner_uid, owner_gid, uid, groups):
    """Return POSIX ACL rights for a principal and its complete group list."""
    if uid == owner_uid:
        return entries["user", None]
    mask = entries.get(("mask", None), 7)
    if ("user", uid) in entries:
        return entries["user", uid] & mask
    permissions = []
    if owner_gid in groups:
        permissions.append(entries["group", None])
    permissions.extend(value for (tag, qualifier), value in entries.items() if tag == "group" and qualifier in groups)
    if permissions:
        combined = 0
        for value in permissions:
            combined |= value
        return combined & mask
    return entries["other", None]


def restricted_acl(text, *, owner_uid, owner_gid, uid, deny_all=False):
    """Remove the leased UID's writes, preserving original effective rights for all other principals."""
    if type(uid) is not int or not 0 < uid < 2**32 - 1 or owner_uid == uid:
        raise ValueError("ACL restriction requires a distinct non-root leased UID")
    entries = parse_acl(text)
    previous = effective_permissions(entries, owner_uid=owner_uid, owner_gid=owner_gid, uid=uid, groups=(uid,))
    mask = entries.get(("mask", None), entries["group", None])
    for key, value in tuple(entries.items()):
        tag, qualifier = key
        if tag == "group" or (tag == "user" and qualifier is not None):
            entries[key] = value & mask
    entries["user", uid] = 0 if deny_all else previous & 5
    entries["mask", None] = mask | entries["user", uid]
    keys = [("user", None), *sorted(key for key in entries if key[0] == "user" and key[1] is not None)]
    keys += [("group", None), *sorted(key for key in entries if key[0] == "group" and key[1] is not None)]
    keys += [("mask", None), ("other", None)]
    return "".join(
        f"{tag}:{'' if qualifier is None else qualifier}:"
        + "".join(
            character if entries[tag, qualifier] & bit else "-" for bit, character in ((4, "r"), (2, "w"), (1, "x"))
        )
        + "\n"
        for tag, qualifier in keys
    )


class AccessAclLibrary:
    def __init__(self):
        library = ctypes.util.find_library("acl")
        if not library:
            raise RuntimeError("libacl is required; refusing to change global permission bits")
        self.library = ctypes.CDLL(library, use_errno=True)
        signatures = {
            "acl_get_file": ([ctypes.c_char_p, ctypes.c_uint], ctypes.c_void_p),
            "acl_set_file": ([ctypes.c_char_p, ctypes.c_uint, ctypes.c_void_p], ctypes.c_int),
            "acl_to_any_text": ([ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char, ctypes.c_int], ctypes.c_void_p),
            "acl_from_text": ([ctypes.c_char_p], ctypes.c_void_p),
            "acl_valid": ([ctypes.c_void_p], ctypes.c_int),
            "acl_free": ([ctypes.c_void_p], ctypes.c_int),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(self.library, name)
            function.argtypes, function.restype = arguments, result

    def read(self, descriptor):
        path = os.fsencode(f"/proc/self/fd/{descriptor}")
        acl = self.library.acl_get_file(path, ACL_TYPE_ACCESS)
        if not acl:
            raise OSError(ctypes.get_errno(), "Cannot read the pinned inode's access ACL")
        text = None
        try:
            text = self.library.acl_to_any_text(acl, None, b"\n", TEXT_NUMERIC_IDS)
            if not text:
                raise OSError(ctypes.get_errno(), "Cannot serialize the original access ACL")
            return ctypes.string_at(text).decode("ascii").strip() + "\n"
        finally:
            if text:
                self.library.acl_free(text)
            self.library.acl_free(acl)

    def write(self, descriptor, text):
        acl = self.library.acl_from_text(text.encode("ascii"))
        if not acl:
            raise OSError(ctypes.get_errno(), "Cannot parse the explicit access ACL")
        try:
            if self.library.acl_valid(acl):
                raise OSError(ctypes.get_errno(), "Invalid explicit access ACL")
            if self.library.acl_set_file(os.fsencode(f"/proc/self/fd/{descriptor}"), ACL_TYPE_ACCESS, acl):
                raise OSError(ctypes.get_errno(), "Cannot set the pinned inode's access ACL")
        finally:
            self.library.acl_free(acl)


class AccessAclLease:
    def __init__(self, uid, *, library=None):
        if type(uid) is not int or not 0 < uid < 2**32 - 1 or uid_processes(uid):
            raise ValueError("An ACL lease requires an unused non-root candidate UID")
        self.uid = uid
        self.library = library if library is not None else AccessAclLibrary()
        self.entries = {}
        self.report = []

    def restrict(self, path, *, expected_stat, deny_all=False):
        path = Path(path)
        descriptor = os.open(path, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            info = os.fstat(descriptor)
            identity = info.st_dev, info.st_ino
            if (
                info.st_uid != 0
                or stat.S_ISLNK(info.st_mode)
                or (info.st_dev, info.st_ino, info.st_rdev, stat.S_IFMT(info.st_mode))
                != (
                    expected_stat.st_dev,
                    expected_stat.st_ino,
                    expected_stat.st_rdev,
                    stat.S_IFMT(expected_stat.st_mode),
                )
            ):
                raise RuntimeError("Reviewed ACL target changed its inode, type, device, or root ownership")
            if identity in self.entries:
                if self.entries[identity]["deny_all"] != deny_all:
                    raise RuntimeError("Conflicting restrictions for aliases of one inode")
                return
            original = self.library.read(descriptor)
            restricted = restricted_acl(
                original, owner_uid=info.st_uid, owner_gid=info.st_gid, uid=self.uid, deny_all=deny_all
            )
            entry = {
                "fd": descriptor,
                "original": original,
                "restricted": restricted,
                "deny_all": deny_all,
                "path": str(path),
            }
            self.entries[identity] = entry
            descriptor = None
            self.library.write(entry["fd"], restricted)
            if parse_acl(self.library.read(entry["fd"])) != parse_acl(restricted):
                raise RuntimeError("Installed access ACL differs from its explicit restriction")
            self.report.append(
                {
                    "path": str(path),
                    "device": info.st_dev,
                    "inode": info.st_ino,
                    "uid": self.uid,
                    "deny_all": deny_all,
                    "original_acl_sha256": hashlib.sha256(original.encode()).hexdigest(),
                    "restricted_acl_sha256": hashlib.sha256(restricted.encode()).hexdigest(),
                }
            )
        except OSError as error:
            raise OSError(error.errno, f"Cannot restrict reviewed access ACL for {path}: {error.strerror}") from error
        finally:
            if descriptor is not None:
                os.close(descriptor)

    def restore(self):
        """Restore original raw ACLs only after every process of the leased UID is gone."""
        if uid_processes(self.uid):
            raise RuntimeError("Cannot restore ACLs before complete candidate UID cleanup")
        failures = []
        for identity, entry in reversed(tuple(self.entries.items())):
            try:
                actual = parse_acl(self.library.read(entry["fd"]))
                original = parse_acl(entry["original"])
                if actual not in (original, parse_acl(entry["restricted"])):
                    raise RuntimeError("A pinned access ACL changed outside this lease")
                if actual != original:
                    self.library.write(entry["fd"], entry["original"])
                if parse_acl(self.library.read(entry["fd"])) != original:
                    raise RuntimeError("Original access ACL restoration did not verify")
                os.close(entry["fd"])
                del self.entries[identity]
            except Exception as error:
                failures.append(error)
        if failures:
            raise RuntimeError("Access ACL restoration failed; abort the entire job") from failures[0]
