"""Public reproduction keeps provisioning explicit, downloads anonymous, and scoring scope fixed."""

import copy
import json
import math
import signal
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from competition.rlvr import model_cache, public_adapter, public_runtime, public_score, reference_runtime, score_model
from competition.rlvr.policy_config import MODEL, REVISION


def tiny_adapter(directory, *, change_config=None, change_header=None):
    """Synthetic shape-only fixture, never loaded by a model or used as a claimed training result."""
    directory.mkdir()
    recipe = {"lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.0, "lora_target_modules": ["q_proj", "v_proj"]}
    base = {
        "model_type": "qwen2",
        "hidden_size": 16,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
    }
    config = {
        "base_model_name_or_path": MODEL,
        "revision": REVISION,
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.0,
        "target_modules": ["v_proj", "q_proj"],
        "bias": "none",
        "init_lora_weights": True,
        "inference_mode": True,
    }
    if change_config:
        change_config(config)
    (directory / "adapter_config.json").write_text(json.dumps(config))
    header, size = {}, 0
    for layer in range(2):
        for module, width in (("q_proj", 16), ("v_proj", 8)):
            for kind, shape in (("A", [8, 16]), ("B", [width, 8])):
                count = math.prod(shape) * 4
                header[f"base_model.model.model.layers.{layer}.self_attn.{module}.lora_{kind}.weight"] = {
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [size, size + count],
                }
                size += count
    if change_header:
        change_header(header)
    encoded = json.dumps(header).encode()
    (directory / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(size))
    return base, recipe


@pytest.mark.parametrize("model", ["base", MODEL])
def test_base_aliases_keep_the_exact_base_commit(model):
    assert public_adapter.select_model(model, None) == (MODEL, REVISION)
    assert public_adapter.select_model(model, REVISION) == (MODEL, REVISION)
    with pytest.raises(ValueError, match="base model revision"):
        public_adapter.select_model(model, "a" * 40)


@pytest.mark.parametrize(
    "model,revision",
    [
        ("other/model", "a" * 40),
        (public_adapter.ADAPTER_REPO, None),
        (public_adapter.ADAPTER_REPO, "main"),
        (public_adapter.ADAPTER_REPO, "A" * 40),
    ],
)
def test_public_adapter_requires_allowlisted_repo_and_immutable_revision(model, revision):
    with pytest.raises(ValueError):
        public_adapter.select_model(model, revision)


def test_shape_validation_accepts_stock_qv_topology(tmp_path):
    directory = tmp_path / "synthetic"
    base, recipe = tiny_adapter(directory)
    assert public_adapter.validate_adapter(directory, base, recipe) == {
        name: public_adapter.file_digest(directory / name) for name in public_adapter.FILES
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("base_model_name_or_path", "different/model"),
        ("revision", "a" * 40),
        ("r", 16),
        ("lora_alpha", 8),
        ("target_modules", ["q_proj", "k_proj"]),
        ("bias", "all"),
        ("use_dora", True),
        ("modules_to_save", ["lm_head"]),
        ("auto_mapping", {"parent_library": "untrusted"}),
    ],
)
def test_adapter_cannot_change_base_or_training_topology(tmp_path, field, value):
    directory = tmp_path / "synthetic"
    base, recipe = tiny_adapter(directory, change_config=lambda config: config.update({field: value}))
    with pytest.raises(ValueError, match="configuration differs"):
        public_adapter.validate_adapter(directory, base, recipe)


@pytest.mark.parametrize("mutation", ["shape", "dtype", "missing", "extra", "overlap", "trailing"])
def test_safe_tensor_inventory_and_byte_coverage_are_complete(tmp_path, mutation):
    def change(header):
        name = next(iter(header))
        if mutation == "shape":
            header[name]["shape"] = [4, 32]
        elif mutation == "dtype":
            header[name]["dtype"] = "F16"
        elif mutation == "missing":
            del header[name]
        elif mutation == "extra":
            header["unrelated.weight"] = copy.deepcopy(header[name])
        elif mutation == "overlap":
            last = next(reversed(header))
            size = header[last]["data_offsets"][1] - header[last]["data_offsets"][0]
            header[last]["data_offsets"] = [0, size]

    directory = tmp_path / "synthetic"
    base, recipe = tiny_adapter(directory, change_header=change)
    if mutation == "trailing":
        with (directory / "adapter_model.safetensors").open("ab") as stream:
            stream.write(b"extra")
    with pytest.raises(ValueError):
        public_adapter.validate_adapter(directory, base, recipe)


def hub_fixture(source, revision, **changes):
    rows = [
        SimpleNamespace(
            rfilename=name,
            size=(source / name).stat().st_size,
            lfs=SimpleNamespace(sha256=public_adapter.file_digest(source / name)),
        )
        for name in public_adapter.FILES
    ]
    rows.append(SimpleNamespace(rfilename="untrusted.py", size=123, lfs=None))
    info = SimpleNamespace(private=False, gated=False, sha=revision, siblings=rows)
    info.__dict__.update(changes)
    calls = []

    def model_info(repo, **kwargs):
        calls.append(("info", repo, kwargs))
        return info

    def download(repo, name, **kwargs):
        calls.append((name, repo, kwargs))
        return str(source / name)

    return SimpleNamespace(model_info=model_info), download, calls


def test_downloads_only_two_safe_files_anonymously_at_exact_commit(tmp_path):
    source = tmp_path / "source"
    base, recipe = tiny_adapter(source)
    revision = "a" * 40
    api, download, calls = hub_fixture(source, revision)
    hashes = public_adapter.download_adapter(
        revision, tmp_path / "adapter", tmp_path / "cache", base, recipe, api=api, download=download
    )
    assert set(hashes) == set(public_adapter.FILES)
    assert [name for name, _, _ in calls] == ["info", *public_adapter.FILES]
    assert all(
        repo == public_adapter.ADAPTER_REPO and opts["token"] is False and opts["revision"] == revision
        for _, repo, opts in calls
    )
    assert all(
        not path.is_symlink() and path.stat().st_mode & 0o777 == 0o600 for path in (tmp_path / "adapter").iterdir()
    )


@pytest.mark.parametrize("changes", [{"private": True}, {"gated": "manual"}, {"sha": "b" * 40}])
def test_nonpublic_or_mutable_adapter_never_downloads_or_requests_auth(tmp_path, changes):
    source = tmp_path / "source"
    base, recipe = tiny_adapter(source)
    api, download, calls = hub_fixture(source, "a" * 40, **changes)
    with pytest.raises(ValueError, match="publicly readable"):
        public_adapter.download_adapter(
            "a" * 40, tmp_path / "adapter", tmp_path / "cache", base, recipe, api=api, download=download
        )
    assert len(calls) == 1 and calls[0][2]["token"] is False


def test_lfs_digest_mismatch_stops_before_model_loading(tmp_path):
    source = tmp_path / "source"
    base, recipe = tiny_adapter(source)
    api, download, _ = hub_fixture(source, "a" * 40)
    original = api.model_info

    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        result.siblings[0].lfs.sha256 = "0" * 64
        return result

    api.model_info = changed
    with pytest.raises(ValueError, match="LFS digest"):
        public_adapter.download_adapter(
            "a" * 40, tmp_path / "adapter", tmp_path / "cache", base, recipe, api=api, download=download
        )


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    root = tmp_path / "runtime"
    root.mkdir(mode=0o700)
    (root / "hub").mkdir()
    record = {
        "root": str(root),
        "cache_dir": str(root / "hub"),
        "harbor_target": str(root / "harbor"),
        "reference_manifest": str(root / "provision/reference-runtime.json"),
        "public_python_target": str(tmp_path / "public"),
    }
    monkeypatch.setattr(public_score, "load_runtime", lambda path: copy.deepcopy(record))
    snapshot = tmp_path / "base-snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}")
    downloads = []

    def download(cache, *, local_files_only):
        downloads.append((cache, local_files_only))
        return str(snapshot)

    monkeypatch.setattr(model_cache, "pinned_snapshot", download)
    return root / "runtime.json", record, downloads


@pytest.mark.parametrize("trained", [False, True])
def test_public_score_executes_existing_offline_scorer_without_installing_or_scope_overrides(
    tmp_path, monkeypatch, runtime, trained
):
    runtime_path, record, downloads = runtime
    calls, adapter_calls = [], []
    monkeypatch.setenv("HF_TOKEN", "synthetic-not-a-credential")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "synthetic-not-a-credential")
    monkeypatch.setenv("HF_ENDPOINT", "https://invalid.example")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    def adapter(revision, directory, cache, base, recipe):
        adapter_calls.append((revision, directory, recipe))
        directory.mkdir()
        for name in public_adapter.FILES:
            (directory / name).write_bytes(b"synthetic driver-only fixture")
        return {name: public_adapter.file_digest(directory / name) for name in public_adapter.FILES}

    def fetcher(command, log, environment, timeout):
        assert command[1:5] == ["-m", "competition.rlvr.public_score", "fetch", "--request"]
        assert timeout == 1500 and log.name == "download.log"
        assert not {
            "HF_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
            "HF_ENDPOINT",
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
        }.intersection(environment)
        public_score.fetch_model(Path(command[-1]))

    monkeypatch.setattr(public_score, "download_adapter", adapter)
    config = public_score.score(
        runtime_path,
        public_adapter.ADAPTER_REPO if trained else "base",
        "a" * 40 if trained else None,
        tmp_path / "score",
        execute=lambda *args: calls.append(args),
        fetcher=fetcher,
    )
    assert set(config) == {
        "schema",
        "cache_dir",
        "adapter",
        "adapter_sha256",
        "harbor_target",
        "reference_manifest",
        "output_directory",
    }
    assert len(downloads) == 1 and downloads[0][1] is False
    assert bool(adapter_calls) == trained
    _, command, environment = calls[0]
    assert command[1:4] == ["-m", "competition.rlvr.score_model", "--config"]
    assert "HF_TOKEN" not in environment and "HUGGING_FACE_HUB_TOKEN" not in environment
    assert environment["HF_HUB_OFFLINE"] == environment["TRANSFORMERS_OFFLINE"] == "1"
    request = Path(command[-1])
    assert json.loads(request.read_text()) == config and request.stat().st_mode & 0o777 == 0o600
    provenance = json.loads(request.with_name("public-model.json").read_text())
    assert provenance["base_revision"] == REVISION and provenance["token_used"] is False
    assert provenance["revision"] == ("a" * 40 if trained else REVISION)


@pytest.mark.parametrize("changed_image", [False, True])
def test_explicit_provisioning_installs_only_pinned_separate_targets(tmp_path, monkeypatch, changed_image):
    monkeypatch.setattr(public_runtime, "check_image", lambda: None)
    monkeypatch.setattr(public_runtime, "source_hashes", lambda: {"synthetic-source": "c" * 64})
    before = {"torch": "unchanged", "halo": "1.3.0"}
    after = {**before, "mini-swe-agent": "2.4.6"}
    if changed_image:
        after["torch"] = "changed"
    inventories = iter((before, after))
    monkeypatch.setattr(reference_runtime, "image_inventory", lambda: next(inventories))
    public = Path("/tmp") / f"halo-public-test-{tmp_path.name}"
    monkeypatch.setattr(reference_runtime, "load_reference_runtime", lambda path: {"public_pythonpath": str(public)})
    monkeypatch.setattr(score_model, "verify_dependencies", lambda target: None)
    monkeypatch.setenv("HF_TOKEN", "synthetic-not-a-credential")
    commands = []

    def runner(command, log, environment, timeout):
        commands.append(command)
        assert "HF_TOKEN" not in environment and 0 < timeout <= 1500
        if "install-public" in command:
            Path(command[command.index("--manifest") + 1]).write_text("{}")

    root = tmp_path / "runtime"
    if changed_image:
        with pytest.raises(RuntimeError, match="changed an existing"):
            public_runtime.provision(root, public, runner=runner)
        assert (root / "incomplete.json").exists() and not (root / "runtime.json").exists()
    else:
        result = public_runtime.provision(root, public, runner=runner)
        assert result["image"] == "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
        assert result["image_distributions"] == after and (root / "runtime.json").exists()
    assert len(commands) == 4 and "--no-deps" in commands[0] and "--no-deps" in commands[1]
    assert "--break-system-packages" in commands[0]
    assert "mini-swe-agent==2.4.6" in commands[0]
    assert commands[1][commands[1].index("--target") + 1] == str(root / "harbor")
    assert commands[-1][commands[-1].index("--target") + 1] == str(public)


def test_download_failure_preserves_request_and_never_starts_scorer(tmp_path, runtime):
    runtime_path, record, _ = runtime
    calls = []

    def fail(command, log, environment, timeout):
        log.write_text("synthetic download failure")
        raise TimeoutError("injected download deadline")

    with pytest.raises(TimeoutError, match="download deadline"):
        public_score.score(
            runtime_path, "base", None, tmp_path / "score", fetcher=fail, execute=lambda *args: calls.append(args)
        )
    requests = list((Path(record["root"]) / "requests").iterdir())
    assert len(requests) == 1 and (requests[0] / "download.json").exists()
    assert (requests[0] / "download.log").read_text() == "synthetic download failure"
    assert not calls and not (tmp_path / "score").exists() and not (requests[0] / "score.json").exists()


@pytest.mark.parametrize("mutation", ["source", "image", "manifest", "cache"])
def test_provisioned_runtime_refuses_changed_source_packages_handoff_or_paths(tmp_path, monkeypatch, mutation):
    root = tmp_path / "runtime"
    root.mkdir(mode=0o700)
    for name in ("hub", "harbor", "provision"):
        (root / name).mkdir()
    manifest = root / "provision/reference-runtime.json"
    manifest.write_text("{}")
    hashes, packages = {"source": "a" * 64}, {"halo": "1.3.0"}
    monkeypatch.setattr(public_runtime, "check_image", lambda: None)
    monkeypatch.setattr(public_runtime, "source_hashes", lambda: hashes)
    monkeypatch.setattr(reference_runtime, "image_inventory", lambda: packages)
    record = {
        "schema": 1,
        "image": public_runtime.IMAGE,
        "root": str(root),
        "cache_dir": str(root / "hub"),
        "harbor_target": str(root / "harbor"),
        "reference_manifest": str(manifest),
        "public_python_target": "/tmp/synthetic-public-target",
        "image_distributions": packages,
        "source_sha256": hashes,
        "reference_manifest_sha256": public_adapter.file_digest(manifest),
    }
    if mutation == "source":
        record["source_sha256"] = {"source": "b" * 64}
    elif mutation == "image":
        record["image_distributions"] = {"halo": "changed"}
    elif mutation == "manifest":
        manifest.write_text("changed")
    else:
        record["cache_dir"] = str(root / "other-cache")
    public_runtime.write_json(root / "runtime.json", record)
    with pytest.raises(ValueError, match="changed"):
        public_runtime.load_runtime(root / "runtime.json")


@pytest.mark.parametrize("forced", [False, True])
def test_public_preparation_timeout_terminates_and_reaps_its_process_group(tmp_path, monkeypatch, forced):
    waits, signals = [], []

    def wait(*, timeout):
        waits.append(timeout)
        if len(waits) == 1 or (forced and len(waits) == 2):
            raise subprocess.TimeoutExpired("trusted preparation", timeout)
        return -15

    monkeypatch.setattr(
        public_runtime.subprocess, "Popen", lambda *args, **kwargs: SimpleNamespace(pid=1234, wait=wait)
    )
    monkeypatch.setattr(public_runtime.os, "killpg", lambda pid, number: signals.append((pid, number)))
    with pytest.raises(subprocess.TimeoutExpired):
        public_runtime.run_command(["trusted-module"], tmp_path / "preparation.log", {}, 3)
    assert waits == ([3, 20, 5] if forced else [3, 20])
    assert signals == ([(1234, signal.SIGTERM), (1234, signal.SIGKILL)] if forced else [(1234, signal.SIGTERM)])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
