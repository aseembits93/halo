"""Private artifact staging rejects drift and publishes provenance only after complete verification."""

import copy
import hashlib
import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest
from huggingface_hub.hf_api import RepoFile

from competition.rlvr.job_inputs import stage_inputs, validate_inputs, verify_remote_inputs

REPO = "codecodes123/halo-rlvr-private"


@pytest.fixture
def specification():
    content = b'{"status":"complete"}\n'
    return {
        "schema": 1,
        "repo_id": REPO,
        "revision": "a" * 40,
        "files": [
            {
                "path": "runs/" + "b" * 32 + "/training-pilot/training/completed.json",
                "destination": "training/completed.json",
                "sha256": hashlib.sha256(content).hexdigest(),
                "bytes": len(content),
            }
        ],
    }


def build_api(specification, *, private=True, revision=None, files=None):
    return SimpleNamespace(
        dataset_info=lambda repo, **kwargs: SimpleNamespace(
            private=private, sha=revision or specification["revision"]
        ),
        get_paths_info=lambda repo, **kwargs: files
        if files is not None
        else [RepoFile(path=row["path"], size=row["bytes"], oid="c" * 40) for row in specification["files"]],
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("path", "/absolute/completed.json"),
        ("path", "runs/" + "b" * 32 + "/../completed.json"),
        ("path", "runs/" + "b" * 32 + "//completed.json"),
        ("path", "sources/completed.json"),
        ("destination", "../completed.json"),
        ("destination", "training/code.py"),
        ("destination", ".downloads/completed.json"),
        ("destination", "training/completed.json\x00"),
        ("sha256", "d" * 63),
        ("bytes", True),
        ("bytes", 0),
        ("bytes", 5 * 1024**3 + 1),
    ],
)
def test_malformed_or_executable_inputs_are_refused(specification, key, value):
    specification["files"][0][key] = value
    with pytest.raises(ValueError):
        validate_inputs(specification, REPO)


@pytest.mark.parametrize("change", ["account", "revision", "schema", "duplicate", "prefix", "aggregate"])
def test_specification_scope_and_complete_inventory_are_bounded(specification, change):
    if change == "account":
        specification["repo_id"] = "another-account/private"
    elif change == "revision":
        specification["revision"] = "main"
    elif change == "schema":
        specification["schema"] = True
    else:
        row = copy.deepcopy(specification["files"][0])
        if change != "duplicate":
            row["path"] = row["path"].replace("completed.json", "second.json")
            row["destination"] += "/child.json" if change == "prefix" else "l"
        if change == "aggregate":
            row["bytes"] = specification["files"][0]["bytes"] = 3 * 1024**3
        specification["files"].append(row)
    with pytest.raises(ValueError):
        validate_inputs(specification, REPO)


@pytest.mark.parametrize("change", ["public", "revision", "missing", "size", "folder"])
def test_remote_drift_is_refused_before_download(specification, change):
    options = {}
    if change == "public":
        options["private"] = False
    elif change == "revision":
        options["revision"] = "d" * 40
    elif change == "missing":
        options["files"] = []
    elif change == "size":
        options["files"] = [RepoFile(path=specification["files"][0]["path"], size=1, oid="c" * 40)]
    else:
        options["files"] = [SimpleNamespace(path=specification["files"][0]["path"], size=1)]
    with pytest.raises(ValueError):
        verify_remote_inputs(build_api(specification, **options), specification, REPO)


@pytest.mark.parametrize("content", [b'{"status":"complete"}\n', b'{"status":"changed!"}\n', b"oversized" * 100])
def test_staging_publishes_only_exact_complete_inputs(tmp_path, specification, content):
    tmp_path.chmod(0o700)
    root, output = tmp_path / "inputs", tmp_path / "output"
    output.mkdir(mode=0o700)
    calls = []

    def download(repo, path, **kwargs):
        calls.append((repo, path, kwargs))
        target = kwargs["local_dir"] / "downloaded.json"
        target.write_bytes(content)
        return str(target)

    if hashlib.sha256(content).hexdigest() != specification["files"][0]["sha256"]:
        with pytest.raises(ValueError, match="Downloaded input"):
            stage_inputs(
                build_api(specification), "synthetic-secret", specification, root, output, REPO, download=download
            )
        assert not (output / "inputs.json").exists()
        return
    result = stage_inputs(
        build_api(specification), "synthetic-secret", specification, root, output, REPO, download=download
    )
    assert result == {**specification, "input_root": str(root)}
    assert json.loads((output / "inputs.json").read_text()) == result
    assert "synthetic-secret" not in (output / "inputs.json").read_text()
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    assert stat.S_IMODE((root / "training/completed.json").stat().st_mode) == 0o600
    assert (root / "training/completed.json").read_bytes() == content
    assert not (root / ".downloads").exists()
    assert calls[0][2]["token"] == "synthetic-secret"
    assert calls[0][2]["revision"] == specification["revision"]


def test_download_cannot_reference_an_external_file(tmp_path, specification):
    tmp_path.chmod(0o700)
    output = tmp_path / "output"
    output.mkdir(mode=0o700)
    external = tmp_path / "outside.json"
    external.write_bytes(b'{"status":"complete"}\n')
    before = os.stat(external)
    with pytest.raises(ValueError, match="outside the private download"):
        stage_inputs(
            build_api(specification),
            "synthetic-secret",
            specification,
            tmp_path / "inputs",
            output,
            REPO,
            download=lambda *args, **kwargs: str(external),
        )
    assert Path(external).stat() == before
    assert not (output / "inputs.json").exists()


def test_oversized_input_specification_is_refused_before_api_use(specification):
    specification["files"][0]["destination"] = "x" * (64 * 1024) + ".json"
    with pytest.raises(ValueError, match="64 KiB"):
        validate_inputs(specification, REPO)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
