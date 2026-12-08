"""Standalone offline scoring keeps fixed evaluation settings and requires all protected evidence."""

import hashlib
import json
import signal
from pathlib import Path
from types import SimpleNamespace

import pytest

from competition.rlvr import paired_evaluation, score_model, staging
from competition.rlvr.grading import invalid_artifact
from competition.rlvr.mini_agent import MINI_VERSION
from competition.rlvr.policy_config import MODEL, REVISION, settings_fingerprint
from competition.rlvr.verifier_sources.bench_common.family_rewards import score


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    paths = {name: tmp_path / name for name in ("cache", "adapter", "harbor", "source")}
    for path in paths.values():
        path.mkdir(mode=0o700)
    (paths["adapter"] / "adapter_config.json").write_text("{}\n")
    (paths["adapter"] / "adapter_model.safetensors").write_bytes(b"synthetic test adapter")
    (paths["harbor"] / "harbor").mkdir()
    metadata = paths["harbor"] / "harbor-0.27.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: harbor\nVersion: 0.27.0\n")
    reference = tmp_path / "reference-runtime.json"
    reference.write_text('{"private": "synthetic runtime"}\n')

    def runtime(path):
        assert Path(path) == reference
        return {
            "public_pythonpath": "/public/opencv-numpy",
            "RLVR_REFERENCE_MANIFEST": str(reference),
            "record": {"manifest_sha256": hashlib.sha256(reference.read_bytes()).hexdigest()},
        }

    for module in (score_model, paired_evaluation, staging):
        monkeypatch.setattr(module, "load_reference_runtime", runtime)
    monkeypatch.setattr(score_model, "ROOT", paths["source"])
    monkeypatch.setattr(score_model.os, "geteuid", lambda: 0)
    monkeypatch.setattr(score_model.sys, "platform", "linux")
    monkeypatch.setattr(score_model, "require_private_roots", lambda roots, workspace: None)
    monkeypatch.setattr(score_model, "WORKSPACE", tmp_path / "workspace")
    config = {
        "schema": 1,
        "cache_dir": str(paths["cache"]),
        "adapter": None,
        "adapter_sha256": {},
        "harbor_target": str(paths["harbor"]),
        "reference_manifest": str(reference),
        "output_directory": str(tmp_path / "score"),
    }
    return config, paths["adapter"]


@pytest.fixture
def workers(monkeypatch):
    calls, events = [], []

    def identity(settings):
        return {
            "model": MODEL,
            "revision": REVISION,
            "tokenizer_sha256": "synthetic-tokenizer",
            "adapter": settings.adapter,
            "adapter_files_sha256": score_model.adapter_fingerprints(settings.adapter),
            "settings_sha256": settings_fingerprint(settings),
        }

    class Policy:
        def __init__(self, settings, directory):
            self.settings = settings

        def identify(self, deadline):
            events.append("identify")
            return identity(self.settings)

    def offline(cache, *, local_files_only):
        assert local_files_only is True
        events.append("offline-cache")
        return cache

    def probe(scratch):
        assert scratch.is_dir()
        events.append("runtime-probe")
        return {"scratch": str(scratch), "preflight_failures": []}

    def references(manifest, output, timeout):
        events.append("full-reference-preflight")
        output.mkdir()
        phases = ["topk-smoke", "contours-smoke", "public-smoke", "topk-full", "contours-full"]
        for name in phases:
            (output / f"{name}.json").write_text("{}\n")
        (output / "phases.json").write_text(json.dumps([{"phase": name, "returncode": 0} for name in phases]))
        return 0

    def launch(path, *, config, settings, timeout):
        launch_config = json.loads(path.read_text())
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
        for key, relative in (
            ("harbor", "harbor/trial/result.json"),
            ("episode", "worker/episode/episode.json"),
            ("submission", "worker/captured.json"),
            ("graded_result", "worker/grading/result.json"),
        ):
            output = path.parent / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(response[key]))
        family = score(report, request["task_id"])
        family["protected_report_sha256"] = hashlib.sha256(
            (path.parent / "worker/grading/result.json").read_bytes()
        ).hexdigest()
        (path.parent / "worker/grading/family-score.json").write_text(json.dumps(family))
        Path(launch_config["output"]).write_text(json.dumps(response))

    monkeypatch.setattr(score_model, "SubprocessPolicy", Policy)
    monkeypatch.setattr(score_model, "build_report", probe)
    monkeypatch.setattr(score_model, "pinned_snapshot", offline)
    monkeypatch.setattr(score_model, "verify_dependencies", lambda target: None)
    monkeypatch.setattr(score_model, "preflight", references)
    monkeypatch.setattr(score_model, "launch_trial", launch)
    # No process signals in these unit tests; the deadline's handler is tested separately with mocked APIs.
    monkeypatch.setattr(score_model.signal, "getitimer", lambda timer: (0.0, 0.0))
    monkeypatch.setattr(score_model.signal, "setitimer", lambda *args: None)
    monkeypatch.setattr(score_model.signal, "signal", lambda *args: signal.SIG_DFL)
    return calls, events


@pytest.mark.parametrize("adapter", [False, True])
def test_one_policy_keeps_both_original_tasks_all_fixed_seeds_and_protected_checks(prepared, workers, adapter):
    config, checkpoint = prepared
    if adapter:
        config.update(adapter=str(checkpoint), adapter_sha256=score_model.adapter_fingerprints(str(checkpoint)))
    calls, events = workers
    result = score_model.run_scoring(config)
    fixed = json.loads(score_model.PLAN_PATH.read_text())
    output = Path(config["output_directory"])
    plan = json.loads((output / "plan.json").read_text())
    assert events[:4] == ["runtime-probe", "runtime-probe", "offline-cache", "full-reference-preflight"]
    assert result["score"] == 0 and result["episodes"] == len(calls) == 6
    assert result["policy"] == ("trained" if adapter else "base")
    assert [(row["task_id"], row["seed"]) for row in calls] == [
        (task, seed) for seed in fixed["seeds"] for task in fixed["tasks"]
    ]
    assert all(row["budget"] == fixed["budget"] for row in calls)
    assert all(row["task_directory"] == str(output / "tasks" / row["task_id"]) for row in calls)
    assert json.loads((output / "config.json").read_text())["tasks_directory"] == str(output / "tasks")
    assert all(
        row["policy"]["temperature"] == 0.8 and row["policy"]["top_p"] == 1.0 and row["policy"]["top_k"] == 0
        for row in calls
    )
    assert set(plan["artifacts"]) & {"base", "trained"} == {result["policy"]}
    assert plan["overall_timeout_seconds"] == 16500
    probe = output / "runtime-probe.json"
    assert plan["artifacts"]["runtime-probe"] == hashlib.sha256(probe.read_bytes()).hexdigest()
    assert {name: row["scratch"] for name, row in json.loads(probe.read_text()).items()} == {
        "output": config["output_directory"],
        "cache": config["cache_dir"],
    }
    assert not (output / "incomplete.json").exists()
    records = [json.loads((output / row).read_text()) for row in result["artifacts"]["records"]]
    with pytest.raises(score_model.IncompleteEvaluation):
        score_model.summarize_model(plan, records[:-1])


@pytest.mark.parametrize(
    "change", ["seeds", "budget", "adapter-hash", "existing-output", "relative-path", "symlink-input"]
)
def test_configuration_cannot_change_protocol_or_use_ambiguous_inputs(prepared, change):
    config, adapter = prepared
    if change in ("seeds", "budget"):
        config[change] = []
    elif change == "adapter-hash":
        config.update(adapter=str(adapter), adapter_sha256={})
    elif change == "existing-output":
        Path(config["output_directory"]).mkdir()
    elif change == "relative-path":
        config["cache_dir"] = "cache"
    else:
        alias = adapter.parent / "cache-alias"
        alias.symlink_to(config["cache_dir"])
        config["cache_dir"] = str(alias)
    with pytest.raises(ValueError):
        score_model.normalize_config(config)


def test_private_root_contract_is_checked_before_output_creation(prepared, monkeypatch):
    config, _ = prepared
    inspected = []

    def refuse(roots, workspace):
        inspected.extend(roots)
        raise RuntimeError("missing root-owned private ancestor")

    monkeypatch.setattr(score_model, "require_private_roots", refuse)
    with pytest.raises(RuntimeError, match="private ancestor"):
        score_model.run_scoring(config)
    assert score_model.ROOT in inspected and Path(config["cache_dir"]) in inspected
    assert not Path(config["output_directory"]).exists()


def test_caller_cannot_supply_a_forged_but_self_consistent_task_package(prepared):
    config, adapter = prepared
    tasks = adapter.parent / "forged-tasks"
    staging.stage_tasks(tasks, reference_manifest=Path(config["reference_manifest"]))
    instruction = tasks / "deepselect-topk/instruction.md"
    instruction.write_text("Changed task instructions\n")
    metadata = instruction.with_name("rlvr.json")
    values = json.loads(metadata.read_text())
    values["instruction_sha256"] = hashlib.sha256(instruction.read_bytes()).hexdigest()
    metadata.write_text(json.dumps(values))
    manifest_path = tasks / "package-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["tasks"]["deepselect-topk"] = values
    for path in (instruction, metadata):
        manifest["files"][str(path.relative_to(tasks))] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    config["tasks_directory"] = str(tasks)
    with pytest.raises(ValueError, match="complete standalone scoring"):
        score_model.run_scoring(config)
    assert not Path(config["output_directory"]).exists()


def test_reference_failure_stops_before_identity_or_native_trial(prepared, workers, monkeypatch):
    config, _ = prepared
    calls, events = workers
    monkeypatch.setattr(score_model, "preflight", lambda *args: 1)
    with pytest.raises(RuntimeError, match="reference preflight"):
        score_model.run_scoring(config)
    assert calls == [] and "identify" not in events
    output = Path(config["output_directory"])
    assert json.loads((output / "incomplete.json").read_text())["completed_episodes"] == 0
    assert not (output / "summary.json").exists()


@pytest.mark.parametrize("failed_scratch", ["output_directory", "cache_dir"])
def test_resource_preflight_failure_preserves_report_and_blocks_all_model_work(
    prepared, workers, monkeypatch, failed_scratch
):
    config, _ = prepared
    inspected = []

    def probe(scratch):
        inspected.append(str(scratch))
        failures = ["synthetic full disk or occupied GPU"] if str(scratch) == config[failed_scratch] else []
        return {"scratch": str(scratch), "preflight_failures": failures}

    monkeypatch.setattr(score_model, "build_report", probe)
    with pytest.raises(RuntimeError, match="Runtime resource preflight"):
        score_model.run_scoring(config)
    assert inspected == [config["output_directory"], config["cache_dir"]]
    calls, events = workers
    assert calls == [] and events == []
    output = Path(config["output_directory"])
    reports = json.loads((output / "runtime-probe.json").read_text())
    assert sum(bool(report["preflight_failures"]) for report in reports.values()) == 1
    assert json.loads((output / "incomplete.json").read_text())["completed_episodes"] == 0
    assert not (output / "summary.json").exists()


@pytest.mark.parametrize("failure", ["infrastructure", "report", "reference", "cancel"])
def test_first_unresolved_or_changed_trial_aborts_without_a_partial_score(prepared, workers, monkeypatch, failure):
    config, _ = prepared
    original = score_model.launch_trial

    def launch(path, **kwargs):
        original(path, **kwargs)
        if failure == "infrastructure":
            raise RuntimeError("synthetic native failure")
        if failure == "cancel":
            raise TimeoutError("synthetic overall deadline")
        if failure == "report":
            (path.parent / "worker/grading/result.json").unlink()
        else:
            Path(config["reference_manifest"]).write_text('{"changed": true}\n')

    monkeypatch.setattr(score_model, "launch_trial", launch)
    with pytest.raises((RuntimeError, ValueError, FileNotFoundError, TimeoutError)):
        score_model.run_scoring(config)
    calls, _ = workers
    assert len(calls) == 1
    output = Path(config["output_directory"])
    failure_record = json.loads((output / "incomplete.json").read_text())
    assert failure_record["completed_episodes"] == 0 and failure_record["action"] == "abort_no_retry_no_score"
    assert not (output / "summary.json").exists()


def test_existing_harbor_target_requires_every_pinned_distribution(prepared, monkeypatch):
    config, _ = prepared
    expected = []
    for line in score_model.REQUIREMENTS_PATH.read_text().splitlines():
        name, version = ("harbor", "0.27.0") if line.startswith("harbor @ ") else line.split("==")
        expected.append(SimpleNamespace(metadata={"Name": name}, version=version))
    monkeypatch.setattr(score_model.importlib.metadata, "distributions", lambda **kwargs: expected)
    monkeypatch.setattr(score_model.importlib.metadata, "version", lambda name: MINI_VERSION)
    score_model.verify_dependencies(config["harbor_target"])
    expected.pop()
    with pytest.raises(ValueError, match="complete pinned"):
        score_model.verify_dependencies(config["harbor_target"])


def test_overall_deadline_runs_cleanup_and_restores_handlers_without_process_signals(monkeypatch):
    handlers, timers, cleanup = {}, [], []

    def install(number, handler):
        prior = handlers.get(number, signal.SIG_DFL)
        handlers[number] = handler
        return prior

    monkeypatch.setattr(score_model.signal, "signal", install)
    monkeypatch.setattr(score_model.signal, "getitimer", lambda timer: (0.0, 0.0))
    monkeypatch.setattr(score_model.signal, "setitimer", lambda *args: timers.append(args))
    with pytest.raises(TimeoutError, match="overall deadline"):
        with score_model.overall_deadline(16500):
            try:
                handlers[signal.SIGALRM](signal.SIGALRM, None)
            finally:
                cleanup.append("graceful supervisor cleanup")
                assert handlers[signal.SIGALRM] == signal.SIG_IGN
    assert cleanup == ["graceful supervisor cleanup"]
    assert timers == [(signal.ITIMER_REAL, 16500), (signal.ITIMER_REAL, 0)]
    assert handlers[signal.SIGALRM] == signal.SIG_DFL
    monkeypatch.setattr(score_model.signal, "getitimer", lambda timer: (10.0, 0.0))
    with pytest.raises(RuntimeError, match="existing process deadline"):
        with score_model.overall_deadline(16500):
            pytest.fail("The active deadline must not be replaced")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
