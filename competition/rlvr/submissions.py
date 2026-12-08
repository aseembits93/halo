"""Copy a stopped candidate's Python submission into trusted verifier storage."""

import ast
import errno
import hashlib
import os
import stat
from pathlib import Path


def capture_submission(workspace: Path, destination: Path, entrypoint: str, *, max_bytes: int = 262144) -> dict:
    """Call after sandbox cleanup; never import the candidate into the trusted process.

    Missing or malformed candidates are policy failures. Unexpected filesystem errors
    propagate so infrastructure faults cannot become model failures in evaluation.
    The caller owns the workspace's ancestors and the destination's parent directory.
    """
    workspace, destination = Path(workspace), Path(destination)
    if not workspace.is_absolute() or not destination.is_absolute():
        raise ValueError("Submission paths must be absolute")
    if type(max_bytes) is not int or max_bytes < 1 or not entrypoint.isidentifier():
        raise ValueError("A positive size limit and Python entrypoint name are required")
    if destination.resolve().is_relative_to(workspace.resolve()):
        raise ValueError("The verifier snapshot must be outside the candidate workspace")
    directory = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            descriptor = os.open("submission.py", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        except OSError as error:
            if error.errno in (errno.ENOENT, errno.ELOOP):
                return {"status": "policy_failure", "reason": "missing_or_symlink_submission"}
            raise
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                return {"status": "policy_failure", "reason": "submission_is_not_one_regular_file"}
            if before.st_size > max_bytes:
                return {"status": "policy_failure", "reason": "submission_exceeds_size_limit"}
            with os.fdopen(descriptor, "rb", closefd=False) as source:
                content = source.read(max_bytes + 1)
            after = os.fstat(descriptor)
            if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_dev,
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
                after.st_ctime_ns,
            ) or after.st_nlink != 1:
                raise RuntimeError("Submission changed after sandbox cleanup")
            if len(content) > max_bytes:
                return {"status": "policy_failure", "reason": "submission_exceeds_size_limit"}
        finally:
            os.close(descriptor)
    finally:
        os.close(directory)
    try:
        tree = ast.parse(content.decode("utf-8"), filename="submission.py")
    except (UnicodeDecodeError, SyntaxError, ValueError, RecursionError):
        return {"status": "policy_failure", "reason": "submission_is_not_valid_python"}
    if not any(isinstance(node, ast.FunctionDef) and node.name == entrypoint for node in tree.body):
        return {"status": "policy_failure", "reason": "missing_entrypoint"}
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(descriptor, "wb", closefd=False) as output:
            output.write(content)
            output.flush()
            os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return {
        "status": "eligible",
        "path": str(destination),
        "sha256": hashlib.sha256(content).hexdigest(),
        "bytes": len(content),
        "entrypoint": entrypoint,
    }
