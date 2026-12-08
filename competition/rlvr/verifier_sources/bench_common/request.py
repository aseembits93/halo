"""Read hidden verifier inputs from a private file instead of public process arguments."""

import argparse
import json
import os
import stat
from pathlib import Path


def load_request(path: Path, tasks) -> argparse.Namespace:
    if not path.is_absolute():
        raise ValueError("Verifier request path must be absolute")
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as source:
        info = os.fstat(source.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_size > 16384
        ):
            raise ValueError("Verifier request must be one private bounded file")
        content = source.read(16385)
    if len(content) > 16384:
        raise ValueError("Verifier request exceeds its size limit")
    values = json.loads(content)
    if set(values) != {"task", "implementation", "output", "seed", "transport"}:
        raise ValueError("Verifier request has unexpected fields")
    if values["task"] not in tasks or values["transport"] != "cuda-ipc":
        raise ValueError("Unknown task or transport")
    if type(values["seed"]) is not int or values["seed"] < 0:
        raise ValueError("Verifier seed must be a nonnegative integer")
    if not all(
        isinstance(values[name], str) and Path(values[name]).is_absolute() for name in ("implementation", "output")
    ):
        raise ValueError("Verifier artifact paths must be absolute")
    return argparse.Namespace(**values)
