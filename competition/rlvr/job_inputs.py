"""Verified immutable private artifacts staged by the credential-owning job bootstrap."""

import hashlib
import json
import os
import re
import shutil
import stat
from pathlib import Path, PurePosixPath

from huggingface_hub import hf_hub_download
from huggingface_hub.hf_api import RepoFile


def validate_inputs(spec, repo_id):
    """Require bounded explicit artifact files from one immutable private dataset revision."""
    if not isinstance(spec, dict) or set(spec) != {"schema", "repo_id", "revision", "files"}:
        raise ValueError("Expected a complete schema-1 private input specification")
    if type(spec["schema"]) is not int or spec["schema"] != 1 or spec["repo_id"] != repo_id:
        raise ValueError("Input artifacts must use this job's authorized private dataset")
    if not isinstance(spec["revision"], str) or not re.fullmatch(r"[0-9a-f]{40}", spec["revision"]):
        raise ValueError("Input artifacts require an immutable 40-character revision")
    if not isinstance(spec["files"], list) or not 0 < len(spec["files"]) <= 1000:
        raise ValueError("Specify between one and 1000 input files")
    if len(json.dumps(spec, ensure_ascii=True, allow_nan=False).encode()) > 64 * 1024:
        raise ValueError("Private input specifications must fit within 64 KiB of the bootstrap argument")
    sources, destinations = set(), set()
    total = 0
    for row in spec["files"]:
        if not isinstance(row, dict) or set(row) != {"path", "destination", "sha256", "bytes"}:
            raise ValueError("Every input file needs its path, destination, digest and byte count")
        for key in ("path", "destination"):
            value = row[key]
            if (
                not isinstance(value, str)
                or not re.fullmatch(r"[A-Za-z0-9_./-]+", value)
                or PurePosixPath(value).is_absolute()
                or str(PurePosixPath(value)) != value
                or any(part in {".", ".."} for part in PurePosixPath(value).parts)
                or PurePosixPath(value).suffix not in {".json", ".jsonl", ".yaml", ".safetensors"}
            ):
                raise ValueError("Input paths must be canonical relative JSON, JSONL, YAML or safetensors files")
        if not re.fullmatch(r"runs/[0-9a-f]{32}/.+", row["path"]):
            raise ValueError("Input sources must belong to a recorded private run")
        if PurePosixPath(row["destination"]).parts[0] == ".downloads":
            raise ValueError("Input destinations cannot occupy the internal download directory")
        if row["path"] in sources or row["destination"] in destinations:
            raise ValueError("Input source and destination paths must be unique")
        sources.add(row["path"])
        destinations.add(row["destination"])
        if not isinstance(row["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            raise ValueError("Every input file needs an exact SHA256 digest")
        if type(row["bytes"]) is not int or not 0 < row["bytes"] <= 5 * 1024**3:
            raise ValueError("Input file sizes must be positive integers below 5 GiB")
        total += row["bytes"]
    if total > 5 * 1024**3:
        raise ValueError("Aggregate private input transfer exceeds 5 GiB")
    if any(str(parent) in destinations for name in destinations for parent in PurePosixPath(name).parents):
        raise ValueError("An input file cannot also be an input directory")


def verify_remote_inputs(api, spec, repo_id):
    """Check privacy, revision and complete remote file sizes before reserving compute."""
    validate_inputs(spec, repo_id)
    info = api.dataset_info(repo_id, revision=spec["revision"])
    if not info.private or info.sha != spec["revision"]:
        raise ValueError("Input dataset must remain private at the exact requested revision")
    files = api.get_paths_info(
        repo_id, paths=[row["path"] for row in spec["files"]], repo_type="dataset", revision=spec["revision"]
    )
    expected = {row["path"]: row["bytes"] for row in spec["files"]}
    if any(not isinstance(item, RepoFile) for item in files) or {item.path: item.size for item in files} != expected:
        raise ValueError("Remote artifact inventory differs from the requested files and sizes")


def stage_inputs(api, token, spec, root, output, repo_id, *, download=hf_hub_download):
    """Copy verified data into private scratch; never put the Hub credential in a child environment."""
    verify_remote_inputs(api, spec, repo_id)
    root, output = Path(root), Path(output)
    if (
        not root.is_absolute()
        or root != root.resolve()
        or root.exists()
        or root.is_symlink()
        or not output.is_absolute()
        or output != output.resolve()
        or not output.is_dir()
        or root.is_relative_to(output)
        or output.is_relative_to(root)
    ):
        raise ValueError("Inputs require a new canonical private root separate from the output directory")
    if not any(
        parent.stat().st_uid == os.geteuid() and stat.S_IMODE(parent.stat().st_mode) == 0o700
        for parent in output.parents
    ):
        raise ValueError("Output artifacts require a private supervisor-owned ancestor")
    root.mkdir(mode=0o700, parents=True)
    if shutil.disk_usage(root).free < 2 * sum(row["bytes"] for row in spec["files"]) + 1024**3:
        raise RuntimeError("Insufficient disk for bounded artifact download and verified copies")
    downloads = root / ".downloads"
    downloads.mkdir(mode=0o700)
    for row in spec["files"]:
        source = Path(
            download(
                repo_id,
                row["path"],
                repo_type="dataset",
                revision=spec["revision"],
                token=token,
                local_dir=downloads,
            )
        )
        if not source.resolve().is_relative_to(downloads) or not source.is_file():
            raise ValueError("Downloaded artifact resolved outside the private download directory")
        destination = root / row["destination"]
        destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        digest, size = hashlib.sha256(), 0
        with source.open("rb") as feed, destination.open("xb") as target:
            os.fchmod(target.fileno(), 0o600)
            while block := feed.read(1024**2):
                size += len(block)
                if size > row["bytes"]:
                    raise ValueError("Downloaded input exceeds its declared size")
                digest.update(block)
                target.write(block)
        if size != row["bytes"] or digest.hexdigest() != row["sha256"]:
            raise ValueError("Downloaded input differs from its declared bytes or digest")
    shutil.rmtree(downloads)
    record = {**spec, "input_root": str(root)}
    with (output / "inputs.json").open("x") as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return record
