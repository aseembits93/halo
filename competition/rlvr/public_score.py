"""Provision explicitly, then score one public pinned policy with the unchanged offline evaluator."""

import argparse
import json
import os
import stat
import sys
import uuid
from pathlib import Path

from ruamel.yaml import YAML

from competition.rlvr import model_cache
from competition.rlvr.policy_config import MODEL, REVISION
from competition.rlvr.public_adapter import FILES, download_adapter, file_digest, select_model
from competition.rlvr.public_runtime import (
    ROOT,
    WORKSPACE,
    canonical,
    environment,
    load_runtime,
    private,
    provision,
    run_command,
    write_json,
)
from competition.rlvr.termination import cleanup_on_termination


def fetch_model(request_path):
    """Run in a fresh trusted process with the clean online environment supplied by score."""
    request_path = canonical(request_path)
    private(request_path.parent)
    info = request_path.stat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or info.st_uid != 0
        or not 0 < info.st_size <= 65536
        or info.st_mode & 0o077
    ):
        raise ValueError("Use the bounded private download request")
    request = json.loads(request_path.read_text())
    if (
        set(request) != {"schema", "model", "revision", "cache_dir", "score_output"}
        or type(request["schema"]) is not int
        or request["schema"] != 1
    ):
        raise ValueError("Expected the complete public download request")
    model, revision = select_model(request["model"], request["revision"])
    cache = canonical(request["cache_dir"])
    private(cache)
    if any(
        path.is_relative_to(ROOT) or path.is_relative_to(WORKSPACE) or WORKSPACE.is_relative_to(path)
        for path in (cache, request_path.parent)
    ):
        raise ValueError("Download artifacts must be outside the source tree and candidate workspace")
    snapshot = Path(model_cache.pinned_snapshot(cache, local_files_only=False))
    hashes = {}
    if model != MODEL:
        recipe = YAML(typ="safe").load(ROOT / "examples/grpo/offline/qwen2/offline-grpo-qwen2.5-coder-cuda.yaml")
        hashes = download_adapter(
            revision,
            request_path.parent / "adapter",
            cache,
            json.loads((snapshot / "config.json").read_text()),
            recipe,
        )
    write_json(
        request_path.with_name("public-model.json"),
        {
            "schema": 1,
            "model": model,
            "revision": revision,
            "base_model": MODEL,
            "base_revision": REVISION,
            "adapter_sha256": hashes,
            "score_output": request["score_output"],
            "token_used": False,
        },
    )


def score(runtime_path, model, revision, output, *, execute=os.execve, fetcher=run_command):
    """Download public model data only, freeze its provenance, then replace this process with score_model."""
    model, revision = select_model(model, revision)
    runtime = load_runtime(runtime_path)
    output = canonical(output)
    if output.exists() or output.is_relative_to(ROOT) or not output.parent.is_dir():
        raise ValueError("Use a new external score output with an existing private parent")
    private(output.parent)
    inputs = [Path(runtime[name]) for name in ("root", "public_python_target")]
    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in (*inputs, WORKSPACE)):
        raise ValueError("Score output must be separate from runtime inputs and the candidate workspace")
    requests = Path(runtime["root"]) / "requests"
    requests.mkdir(mode=0o700, exist_ok=True)
    request = requests / uuid.uuid4().hex
    request.mkdir(mode=0o700)
    cache = Path(runtime["cache_dir"])
    download_request = request / "download.json"
    write_json(
        download_request,
        {"schema": 1, "model": model, "revision": revision, "cache_dir": str(cache), "score_output": str(output)},
    )
    fetcher(
        [sys.executable, "-m", "competition.rlvr.public_score", "fetch", "--request", str(download_request)],
        request / "download.log",
        environment(cache, request / "download-home", online=True),
        1500,
    )
    adapter = request / "adapter" if model != MODEL else None
    hashes = {name: file_digest(adapter / name) for name in FILES} if adapter else {}
    downloaded = json.loads((request / "public-model.json").read_text())
    expected = {
        "schema": 1,
        "model": model,
        "revision": revision,
        "base_model": MODEL,
        "base_revision": REVISION,
        "adapter_sha256": hashes,
        "score_output": str(output),
        "token_used": False,
    }
    if downloaded != expected:
        raise ValueError("The download worker's pinned public model evidence changed")
    config = {
        "schema": 1,
        "cache_dir": str(cache),
        "adapter": str(adapter) if adapter else None,
        "adapter_sha256": hashes,
        "harbor_target": runtime["harbor_target"],
        "reference_manifest": runtime["reference_manifest"],
        "output_directory": str(output),
    }
    config_path = request / "score.json"
    write_json(config_path, config)
    # Recheck every source/runtime binding after downloads and before any reference or model execution.
    if load_runtime(runtime_path) != runtime:
        raise ValueError("Runtime changed while preparing the public model")
    os.chdir(ROOT)
    execute(
        sys.executable,
        [sys.executable, "-m", "competition.rlvr.score_model", "--config", str(config_path)],
        environment(cache, request / "home"),
    )
    return config  # Only injectable CPU-test executors return; production uses execve.


@cleanup_on_termination()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("provision", help="Explicit runtime patch; never invoked by score")
    prepare.add_argument("--runtime-root", type=Path, required=True)
    prepare.add_argument("--public-python-target", type=Path, required=True)
    evaluate = commands.add_parser("score", help="Install-free single-model score; public downloads only")
    evaluate.add_argument("--runtime", type=Path, required=True)
    evaluate.add_argument("--model", required=True)
    evaluate.add_argument("--revision")
    evaluate.add_argument("--output", type=Path, required=True)
    fetch = commands.add_parser("fetch", help="Internal trusted download worker; use score for evaluation")
    fetch.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "provision":
        provision(args.runtime_root, args.public_python_target)
        sys.stdout.write(
            json.dumps({"runtime": str(args.runtime_root / "runtime.json"), "status": "provisioned_not_scored"}) + "\n"
        )
    elif args.command == "score":
        score(args.runtime, args.model, args.revision, args.output)
    else:
        fetch_model(args.request)


if __name__ == "__main__":
    main()
