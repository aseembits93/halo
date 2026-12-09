"""Explicit reproducible runtime patch for the public Halo 1.3.0 image; no model scoring or uploads."""

import importlib
import importlib.metadata
import json
import os
import platform
import signal
import stat
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

from competition.rlvr import reference_runtime
from competition.rlvr.policy_config import InferenceSettings, clean_environment
from competition.rlvr.public_adapter import file_digest

ROOT = Path(__file__).resolve().parents[2]
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MINI_VERSION = "2.4.6"
EVAL_SHA256 = "38ba60abdb9f4d5adf1b8b7b3977e14355fbddf050dc7d99f11c9208e2cda1fc"
WORKSPACE = Path("/tmp/halo-agent-workspace")


def canonical(path):
    path = Path(path)
    if not path.is_absolute() or path != path.resolve():
        raise ValueError("Use canonical absolute paths without symlinks")
    return path


def private(directory):
    directory = canonical(directory)
    if not directory.is_dir() or not any(
        path.stat().st_uid == 0 and stat.S_IMODE(path.stat().st_mode) == 0o700
        for path in (directory, *directory.parents)
    ):
        raise ValueError("Source and private artifacts require a root-owned mode-0700 ancestor")


def check_image():
    if (
        os.geteuid() != 0
        or sys.platform != "linux"
        or platform.machine() != "x86_64"
        or sys.version_info[:2] != (3, 12)
    ):
        raise RuntimeError("Run as root in the Linux x86-64 Python 3.12 public Halo Hopper 1.3.0 image")
    if importlib.metadata.version("halo") != "1.3.0":
        raise RuntimeError("This runtime patch is pinned to Halo 1.3.0")
    private(ROOT)
    if file_digest(ROOT / "competition/rlvr/eval_plan.json") != EVAL_SHA256:
        raise ValueError("The original evaluation plan bytes changed")


def write_json(path, value):
    with Path(path).open("x") as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def environment(cache, home, *, online=False):
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    (home / "hf").mkdir(mode=0o700, exist_ok=True)
    result = {**clean_environment(InferenceSettings(cache_dir=str(cache)), home), "PYTHONPATH": str(ROOT)}
    if online:
        result.pop("HF_HUB_OFFLINE")
        result.pop("TRANSFORMERS_OFFLINE")
    return result


def run_command(command, log, env, timeout):
    if timeout <= 0:
        raise TimeoutError("Public runtime provisioning exhausted the fixed preparation allowance")
    with log.open("xb") as output:
        process = subprocess.Popen(
            command, env=env, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=output, stderr=output, start_new_session=True
        )
        try:
            code = process.wait(timeout=timeout)
        except BaseException:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
            raise
    if code:
        raise RuntimeError(f"Runtime provisioning exited {code}; inspect {log}")


def source_hashes():
    directory = ROOT / "competition/rlvr"
    files = [*directory.glob("*.py"), *directory.glob("*.jinja"), *(directory / "verifier_sources").rglob("*.py")]
    for task in ("deepselect-topk", "opencv-contours"):
        files.extend(path for path in (directory / "task_sources" / task).rglob("*") if path.is_file())
    files.extend(
        directory / name
        for name in ("eval_plan.json", "training_plan.json", "grader_sources.json", "harbor-requirements.txt")
    )
    files.append(ROOT / "examples/grpo/offline/qwen2/offline-grpo-qwen2.5-coder-cuda.yaml")
    return {str(path): file_digest(path) for path in sorted(files)}


def provision(runtime_root, public_target, *, runner=run_command):
    """Install only explicit runtime additions; keep Halo's existing distributions unchanged."""
    check_image()
    root, public = canonical(runtime_root), canonical(public_target)
    if root.exists() or public.exists() or not root.parent.is_dir() or not public.parent.is_dir():
        raise ValueError("Provisioning requires new runtime/public targets with existing parents")
    for a, b in ((root, ROOT), (public, ROOT), (root, public), (root, WORKSPACE), (public, WORKSPACE)):
        if a.is_relative_to(b) or b.is_relative_to(a):
            raise ValueError("Private runtime, public target, checkout and candidate workspace must be separate")
    for parent in public.parents:
        info = parent.stat()
        if info.st_uid != 0 or not info.st_mode & 0o001 or (info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX):
            raise ValueError("The public target needs root-owned searchable ancestors protected from replacement")
    before = reference_runtime.image_inventory()
    if before.get("mini-swe-agent") not in (None, MINI_VERSION):
        raise ValueError("Refuse replacing a different preinstalled mini-swe-agent version")
    root.mkdir(mode=0o700)
    cache, evidence = root / "hub", root / "provision"
    cache.mkdir(mode=0o700)
    evidence.mkdir(mode=0o700)
    env = environment(cache, root / "home", online=True)
    manifest = evidence / "reference-runtime.json"
    commands = [
        (
            "mini",
            [
                "uv",
                "--no-config",
                "pip",
                "install",
                "--python",
                sys.executable,
                "--break-system-packages",
                "--no-deps",
                "--index-url",
                "https://pypi.org/simple",
                f"mini-swe-agent=={MINI_VERSION}",
            ],
        ),
        (
            "harbor",
            [
                "uv",
                "--no-config",
                "pip",
                "install",
                "--python",
                sys.executable,
                "--target",
                str(root / "harbor"),
                "--no-deps",
                "--index-url",
                "https://pypi.org/simple",
                "--requirement",
                str(ROOT / "competition/rlvr/harbor-requirements.txt"),
            ],
        ),
    ]
    for kind, target in (("install", root / "references"), ("install-public", public)):
        commands.append(
            (
                kind,
                [
                    sys.executable,
                    "-m",
                    "competition.rlvr.reference_runtime",
                    kind,
                    "--target",
                    str(target),
                    "--manifest",
                    str(manifest),
                    "--output",
                    str(evidence),
                ],
            )
        )
    deadline = time.monotonic() + 1500
    try:
        for name, command in commands:
            runner(command, evidence / f"{name}.log", env, deadline - time.monotonic())
        after = reference_runtime.image_inventory()
        if after != {**before, "mini-swe-agent": MINI_VERSION}:
            raise RuntimeError("Runtime provisioning changed an existing Halo image distribution")
        # The scorer imports mini-swe-agent, which did not exist before the explicit patch.
        importlib.import_module("competition.rlvr.score_model").verify_dependencies(str(root / "harbor"))
        if reference_runtime.load_reference_runtime(manifest)["public_pythonpath"] != str(public):
            raise ValueError("Provisioning returned a different public self-test target")
        record = {
            "schema": 1,
            "image": IMAGE,
            "root": str(root),
            "cache_dir": str(cache),
            "harbor_target": str(root / "harbor"),
            "reference_manifest": str(manifest),
            "public_python_target": str(public),
            "image_distributions": after,
            "source_sha256": source_hashes(),
            "reference_manifest_sha256": file_digest(manifest),
        }
        write_json(root / "runtime.json", record)
        return record
    except BaseException as error:
        write_json(root / "incomplete.json", {"status": "incomplete", "error": f"{type(error).__name__}: {error}"})
        raise


def load_runtime(path):
    check_image()
    path = canonical(path)
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or info.st_uid != 0
        or info.st_mode & 0o077
        or info.st_size > 1024**2
    ):
        raise ValueError("Use the private bounded provisioning manifest")
    record = json.loads(path.read_text())
    expected_keys = {
        "schema",
        "image",
        "root",
        "cache_dir",
        "harbor_target",
        "reference_manifest",
        "public_python_target",
        "image_distributions",
        "source_sha256",
        "reference_manifest_sha256",
    }
    if (
        set(record) != expected_keys
        or type(record.get("schema")) is not int
        or record.get("schema") != 1
        or record.get("image") != IMAGE
        or record.get("root") != str(path.parent)
        or record.get("cache_dir") != str(path.parent / "hub")
        or record.get("harbor_target") != str(path.parent / "harbor")
        or record.get("reference_manifest") != str(path.parent / "provision/reference-runtime.json")
        or record.get("source_sha256") != source_hashes()
        or record.get("image_distributions") != reference_runtime.image_inventory()
        or record.get("reference_manifest_sha256") != file_digest(record["reference_manifest"])
    ):
        raise ValueError("Provisioned runtime, original source or image inventory changed")
    for name in ("root", "cache_dir", "harbor_target"):
        private(Path(record[name]))
    private(Path(record["reference_manifest"]).parent)
    importlib.import_module("competition.rlvr.score_model").verify_dependencies(record["harbor_target"])
    if (
        reference_runtime.load_reference_runtime(record["reference_manifest"])["public_pythonpath"]
        != record["public_python_target"]
    ):
        raise ValueError("Public runtime binding changed")
    return record
