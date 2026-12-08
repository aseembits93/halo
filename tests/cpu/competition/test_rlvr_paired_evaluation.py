"""Serial paired orchestration with synthetic outcomes and no model or Harbor process execution."""

import hashlib
import json
import signal
import subprocess
from pathlib import Path

import pytest

from competition.rlvr import paired_evaluation as driver
from competition.rlvr import staging
from competition.rlvr.grading import invalid_artifact
from competition.rlvr.mini_agent import MINI_VERSION
from competition.rlvr.policy_config import MODEL, REVISION, settings_fingerprint
from competition.rlvr.staging import stage_tasks
from competition.rlvr.verifier_sources.bench_common.family_rewards import score


def identity(settings):
    return {
        "model": MODEL,
        "revision": REVISION,
        "precision": "bfloat16",
        "tokenizer_sha256": "synthetic-tokenizer",
        "adapter": settings.adapter,
        "adapter_files_sha256": driver.adapter_fingerprints(settings.adapter),
        "settings_sha256": settings_fingerprint(settings),
    }


@pytest.fixture
def configuration(tmp_path, monkeypatch):
    cache, adapter, harbor = (tmp_path / name for name in ("cache", "adapter", "harbor-deps"))
    for path in (cache, adapter, harbor / "harbor", harbor / "harbor-0.27.0.dist-info"):
        path.mkdir(parents=True)
    (harbor / "harbor/__init__.py").write_text("# Synthetic installation metadata for orchestration tests.\n")
    (harbor / "harbor-0.27.0.dist-info/METADATA").write_text("Name: harbor\nVersion: 0.27.0\n")
    (adapter / "adapter_config.json").write_text('{"synthetic": true}\n')
    (adapter / "adapter_model.safetensors").write_bytes(b"synthetic adapter fixture")
    reference = tmp_path / "reference-manifest.json"
    reference.write_text(json.dumps({"private": {"providers": {"flashinfer-python": {"version": "0.7.6"}}}}))

    def runtime(path):
        assert Path(path) == reference
        content = reference.read_bytes()
        return {
            "public_pythonpath": "/public/opencv-numpy",
            "RLVR_REFERENCE_MANIFEST": str(reference),
            "PYTHONPATH": "/private/reference-target",
            "FLASHINFER_WORKSPACE_BASE": "/private/reference-cache",
            "record": {"manifest_sha256": hashlib.sha256(content).hexdigest(), **json.loads(content)},
        }

    monkeypatch.setattr(driver, "load_reference_runtime", runtime)
    monkeypatch.setattr(staging, "load_reference_runtime", runtime)
    tasks = tmp_path / "tasks"
    stage_tasks(tasks, reference_manifest=reference)
    monkeypatch.setattr(driver, "WORKSPACE", tmp_path / "fixed-workspace")
    return {
        "schema": 1,
        "cache_dir": str(cache),
        "adapter": str(adapter),
        "tasks_directory": str(tasks),
        "harbor_target": str(harbor),
        "reference_manifest": str(reference),
        "output_directory": str(tmp_path / "evaluation"),
        "seeds": [99, 11, 42],
        "budget": {"actions": 2, "prompt_tokens": 128, "action_tokens": 32, "wall_seconds": 10},
    }


@pytest.fixture
def mocked_workers(monkeypatch):
    calls, probes = [], []

    class Policy:
        def __init__(self, settings, directory):
            self.settings = settings

        def identify(self, deadline):
            probes.append(self.settings.adapter)
            return identity(self.settings)

    def launch(launch_path, *, config, settings, timeout):
        launch_config = json.loads(launch_path.read_text())
        request = json.loads(Path(launch_config["request"]).read_text())
        calls.append(request)
        report = invalid_artifact(request["task_id"], request["seed"], "synthetic invalid artifact")
        response = {
            "episode": {
                "harness": "mini-swe-agent",
                "mini_version": MINI_VERSION,
                "policy": identity(settings),
                "seed": request["seed"],
                "budget": request["budget"],
                "task": {"task_id": request["task_id"]},
                "turns": [],
                "exit_status": "TimeExceeded",
            },
            "submission": {"status": "policy_failure", "reason": "synthetic invalid artifact"},
            "graded_result": report,
            "harbor": {"exception_info": None, "verifier_result": {"rewards": {"reward": 0.0}}},
        }
        directory = launch_path.parent
        for key, relative in (
            ("harbor", "harbor/trial/result.json"),
            ("episode", "worker/episode/episode.json"),
            ("submission", "worker/captured.json"),
            ("graded_result", "worker/grading/result.json"),
        ):
            path = directory / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(response[key]))
        (directory / "worker/policy").mkdir()
        family = score(report, request["task_id"])
        family["protected_report_sha256"] = hashlib.sha256(
            (directory / "worker/grading/result.json").read_bytes()
        ).hexdigest()
        (directory / "worker/grading/family-score.json").write_text(json.dumps(family))
        Path(launch_config["output"]).write_text(json.dumps(response))

    monkeypatch.setattr(driver, "SubprocessPolicy", Policy)
    monkeypatch.setattr(driver, "launch_trial", launch)
    return calls, probes


def test_complete_alternating_pairs_are_required_before_summary(configuration, mocked_workers):
    calls, probes = mocked_workers
    summary = driver.run_evaluation(configuration)
    output = Path(configuration["output_directory"])
    plan = json.loads((output / "plan.json").read_text())
    assert len(calls) == summary["episodes"] == 12 and summary["pairs_per_task"] == 3
    assert [
        (row["task_id"], row["seed"], "base" if row["policy"]["adapter"] is None else "trained") for row in calls
    ] == [(row["task"], row["seed"], row["policy"]) for row in plan["entries"]]
    assert len(probes) == 2 + 4 * len(calls) + 2  # Initial, both sides before/after each trial, and final checks.
    assert summary["base"] == summary["trained"] == 0 and not (output / "incomplete.json").exists()
    assert len(list(output.glob("trial-*/record.json"))) == 12
    assert all(Path(row["workspace"]) == driver.WORKSPACE for row in calls)
    settings = [{key: value for key, value in row["policy"].items() if key != "adapter"} for row in calls]
    assert all(value == settings[0] for value in settings)
    assert (output / "config.json").stat().st_mode & 0o077 == 0
    reference = Path(configuration["reference_manifest"])
    assert plan["artifacts"]["reference-manifest"] == hashlib.sha256(reference.read_bytes()).hexdigest()
    frozen = json.loads((output / "frozen-config.json").read_text())
    assert frozen["reference_runtime"]["private"]["providers"]["flashinfer-python"]["version"] == "0.7.6"


def test_first_native_failure_aborts_without_retry_or_partial_aggregate(configuration, mocked_workers, monkeypatch):
    original = driver.launch_trial
    launches = []

    def fail(path, **kwargs):
        launches.append(path)
        if len(launches) == 2:
            raise RuntimeError("synthetic native Harbor infrastructure failure")
        original(path, **kwargs)

    monkeypatch.setattr(driver, "launch_trial", fail)
    with pytest.raises(RuntimeError, match="synthetic native"):
        driver.run_evaluation(configuration)
    output = Path(configuration["output_directory"])
    assert len(launches) == 2 and len(list(output.glob("trial-*/record.json"))) == 1
    failure = json.loads((output / "incomplete.json").read_text())
    assert failure["completed_episodes"] == 1 and failure["action"] == "abort_job_no_retry"
    assert not (output / "summary.json").exists()


@pytest.mark.parametrize(
    "change",
    ["adapter", "config", "identity", "missing_report", "workspace", "reference_manifest", "reference_provider"],
)
def test_post_trial_drift_or_missing_evidence_aborts_every_remaining_trial(
    configuration, mocked_workers, monkeypatch, change
):
    original = driver.launch_trial

    def changed(path, **kwargs):
        original(path, **kwargs)
        if change == "adapter":
            (Path(configuration["adapter"]) / "adapter_model.safetensors").write_bytes(b"different adapter")
        elif change == "config":
            file = path.parent.parent / "config.json"
            value = json.loads(file.read_text())
            value["budget"]["actions"] += 1
            file.write_text(json.dumps(value))
        elif change == "identity":
            file = path.parent / "response.json"
            value = json.loads(file.read_text())
            value["episode"]["policy"]["tokenizer_sha256"] = "different-tokenizer"
            file.write_text(json.dumps(value))
            (path.parent / "worker/episode/episode.json").write_text(json.dumps(value["episode"]))
        elif change == "missing_report":
            (path.parent / "worker/grading/result.json").unlink()
        elif change == "reference_manifest":
            Path(configuration["reference_manifest"]).write_text('{"changed":true}')
        elif change == "reference_provider":
            load = driver.load_reference_runtime

            def changed_runtime(manifest):
                runtime = load(manifest)
                runtime["record"]["private"]["providers"]["flashinfer-python"]["version"] = "different"
                return runtime

            monkeypatch.setattr(driver, "load_reference_runtime", changed_runtime)
        else:
            driver.WORKSPACE.mkdir()

    monkeypatch.setattr(driver, "launch_trial", changed)
    with pytest.raises((ValueError, RuntimeError, FileNotFoundError)):
        driver.run_evaluation(configuration)
    assert len(mocked_workers[0]) == 1
    assert not (Path(configuration["output_directory"]) / "summary.json").exists()


def test_missing_public_runtime_refuses_original_evaluation_before_generation(
    configuration, mocked_workers, monkeypatch
):
    load = driver.load_reference_runtime
    monkeypatch.setattr(
        driver, "load_reference_runtime", lambda manifest: {**load(manifest), "public_pythonpath": None}
    )
    with pytest.raises(ValueError, match="public OpenCV"):
        driver.run_evaluation(configuration)
    assert mocked_workers[0] == [] and not Path(configuration["output_directory"]).exists()


def test_identity_drift_before_first_trial_prevents_generation(configuration, mocked_workers, monkeypatch):
    original = driver.SubprocessPolicy.identify
    count = 0

    def changed(self, deadline):
        nonlocal count
        count += 1
        result = original(self, deadline)
        if count == 3:
            result["precision"] = "float32"
        return result

    monkeypatch.setattr(driver.SubprocessPolicy, "identify", changed)
    with pytest.raises(ValueError, match="identity changed"):
        driver.run_evaluation(configuration)
    assert mocked_workers[0] == []


@pytest.mark.parametrize("seeds", [[1, 2], [1, 1, 2], [True, 2, 3]])
def test_invalid_pair_declaration_is_rejected_before_output_creation(configuration, seeds):
    configuration["seeds"] = seeds
    with pytest.raises(ValueError, match="three distinct"):
        driver.run_evaluation(configuration)
    assert not Path(configuration["output_directory"]).exists()


def test_existing_output_cannot_be_resumed_or_overwritten(configuration):
    output = Path(configuration["output_directory"])
    output.mkdir()
    (output / "summary.json").write_text("preserve")
    with pytest.raises(FileExistsError):
        driver.run_evaluation(configuration)
    assert (output / "summary.json").read_text() == "preserve"


def test_hard_timeout_sends_term_then_kill_and_never_forwards_private_values(configuration, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret-token")
    settings = driver._policies(driver.normalize_config(configuration))["base"]
    launch_path = tmp_path / "private-launch.json"
    launch_path.write_text('{"seed": 987654321, "budget": 1234567}')
    calls, signals = [], []

    class StuckProcess:
        pid = 123456
        returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout):
            if self.returncode is None:
                raise subprocess.TimeoutExpired("synthetic process", timeout)
            return self.returncode

    process = StuckProcess()

    def launch(argv, **kwargs):
        calls.append((argv, kwargs))
        return process

    def killpg(pid, number):
        signals.append(number)
        if number == signal.SIGKILL:
            process.returncode = -number

    monkeypatch.setattr(driver.subprocess, "Popen", launch)
    monkeypatch.setattr(driver.os, "killpg", killpg)
    with pytest.raises(subprocess.TimeoutExpired):
        driver.launch_trial(launch_path, config=configuration, settings=settings, timeout=10)
    assert signals == [signal.SIGTERM, signal.SIGKILL]
    assert calls[0][0][1:] == ["-m", "competition.rlvr.harbor_bridge", "--config", str(launch_path)]
    assert not any(value in " ".join(calls[0][0]) for value in ("987654321", "1234567", "secret-token"))
    assert "HF_TOKEN" not in calls[0][1]["env"]
    assert calls[0][1]["env"]["PYTHONPATH"].split(":")[0] == configuration["harbor_target"]
    assert calls[0][1]["env"]["RLVR_REFERENCE_MANIFEST"] == configuration["reference_manifest"]
    assert "FLASHINFER_WORKSPACE_BASE" not in calls[0][1]["env"]
    assert "/private/reference-target" not in calls[0][1]["env"]["PYTHONPATH"]
    assert calls[0][1]["start_new_session"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
