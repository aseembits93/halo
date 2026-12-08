"""Real Harbor lifecycle tests with explicitly synthetic, subprocess-mocked workers."""

import asyncio
import hashlib
import json
import os
import signal
import stat
import sys
import tempfile
from pathlib import Path

import pytest

pytest.importorskip("harbor", reason="Run with the isolated Harbor 0.27 dependency target")

from competition.rlvr import harbor_bridge as bridge  # noqa: E402
from competition.rlvr.filesystem_boundary import require_private_roots  # noqa: E402
from competition.rlvr.sandbox import CommandEnvironment  # noqa: E402


@pytest.fixture
def request_config(tmp_path, monkeypatch):
    monkeypatch.delenv("RLVR_REFERENCE_MANIFEST", raising=False)
    (tmp_path / "cache").mkdir(mode=0o700)
    task = tmp_path / "diagnostic_task"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "instruction.md").write_text("Synthetic adapter test, not an evaluated task.\n")
    (task / "tests" / "test.sh").write_text("#!/bin/sh\nexit 97\n")
    (task / "task.toml").write_text(
        'schema_version = "1.4"\n[environment]\ngpus = 1\nnetwork_mode = "no-network"\n'
        '[agent]\nnetwork_mode = "no-network"\n[verifier]\nenvironment_mode = "shared"\n'
        'network_mode = "no-network"\n'
    )
    return bridge.validate_request(
        {
            "schema": 1,
            "operation": "episode",
            "task_id": "diagnostic_task",
            "task_directory": str(task),
            "output_directory": str(tmp_path / "worker-output"),
            "workspace": str(tmp_path / "workspace"),
            "budget": {
                "actions": 2,
                "prompt_tokens": 128,
                "action_tokens": 64,
                "wall_seconds": 30,
                "observation_chars": 400,
            },
            "seed": 11,
            "policy": {"cache_dir": str(tmp_path / "cache"), "max_prompt_tokens": 128, "max_new_tokens": 64},
        }
    )


def trial_options(tmp_path):
    return {
        "halo_python": sys.executable,
        "trials_dir": tmp_path / "trials",
        "trial_name": "diagnostic",
        "grade_timeout_seconds": 30,
    }


@pytest.fixture
def worker(monkeypatch):
    calls = []

    class CompletedProcess:
        returncode = 0

        async def wait(self):
            return self.returncode

    async def launch(*argv, **kwargs):
        request = json.loads(Path(argv[argv.index("--request") + 1]).read_text())
        calls.append((request, argv, kwargs))
        if request["operation"] == "episode":
            output = Path(request["output_directory"])
            output.mkdir()
            content = b"def solution():\n    return 1\n"
            snapshot = output / "submission.py"
            snapshot.write_bytes(content)
            response = {
                "episode": {
                    "seed": request["seed"],
                    "budget": request["budget"],
                    "policy": {
                        "settings_sha256": hashlib.sha256(
                            json.dumps(request["policy"], sort_keys=True).encode()
                        ).hexdigest()
                    },
                    "turns": [{"prompt_ids": [1, 2, 3], "completion_ids": [4, 5]}],
                },
                "submission": {
                    "status": "eligible",
                    "path": str(snapshot),
                    "bytes": len(content),
                    "sha256": hashlib.sha256(content).hexdigest(),
                },
            }
        else:
            response = {"rewards": {"reward": 0.4}, "graded_result": {"synthetic_test_fixture": True}}
        Path(argv[argv.index("--output") + 1]).write_text(json.dumps(response))
        return CompletedProcess()

    monkeypatch.setattr(bridge.asyncio, "create_subprocess_exec", launch)
    return calls


def test_native_trial_records_phases_artifacts_and_protected_reward(request_config, tmp_path, worker, monkeypatch):
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "PYTHONPATH", "LD_PRELOAD"):
        monkeypatch.setenv(key, "never-forward-this")
    result = asyncio.run(bridge.run_trial(request_config, **trial_options(tmp_path)))
    assert [call[0]["operation"] for call in worker] == ["episode", "grade"]
    assert result["harbor"]["verifier_result"]["rewards"] == {"reward": 0.4}
    assert result["graded_result"] == {"synthetic_test_fixture": True}
    assert result["harbor"]["exception_info"] is None
    directory = tmp_path / "trials" / "diagnostic"
    assert (directory / "artifacts" / "app" / "submission.py").read_bytes() == Path(
        result["submission"]["path"]
    ).read_bytes()
    assert (directory / "verifier" / "graded-result.json").is_file()
    assert (directory / "config.json").is_file() and (directory / "lock.json").is_file()
    for request, argv, options in worker:
        assert request["seed"] == request_config["seed"] and request["budget"] == request_config["budget"]
        assert argv[:3] == (sys.executable, "-m", "competition.rlvr.episode_worker")
        assert options["start_new_session"]
        assert "never-forward-this" not in options["env"].values()
        assert options["env"]["HF_HUB_OFFLINE"] == "1"


def test_start_materializes_private_hf_home_without_redirecting_the_offline_model_cache(request_config, tmp_path):
    if os.geteuid() != 0:
        pytest.skip("The live command boundary requires the root Linux image")

    async def check():
        trial = await bridge.Trial.create(bridge.build_trial_config(request_config, **trial_options(tmp_path)))
        environment = trial.agent_environment
        await environment.start(force_build=False)
        try:
            values = bridge.clean_environment(
                bridge.InferenceSettings(**request_config["policy"]), environment.control / "home"
            )
            roots = tuple(Path(values[name]) for name in ("HOME", "HF_HOME", "HF_HUB_CACHE"))
            for root in roots:
                assert root.is_dir() and root.stat().st_uid == 0 and stat.S_IMODE(root.stat().st_mode) == 0o700
            require_private_roots(roots, Path(request_config["workspace"]))
            assert values["HF_HUB_CACHE"] == request_config["policy"]["cache_dir"]
            assert values["HF_HUB_CACHE"] != values["HF_HOME"]
            assert values["HF_HUB_OFFLINE"] == values["TRANSFORMERS_OFFLINE"] == "1"
        finally:
            await environment.stop(delete=True)

    asyncio.run(check())


def test_started_harbor_home_satisfies_real_command_environment_preflight(request_config, tmp_path, monkeypatch):
    if os.environ.get("RLVR_SANDBOX_TESTS") != "1":
        pytest.skip("Explicit root Linux image test: RLVR_SANDBOX_TESTS=1")
    assert sys.platform == "linux" and os.geteuid() == 0
    with tempfile.TemporaryDirectory(prefix="halo-harbor-command-", dir="/tmp") as temporary:
        parent = Path(temporary)
        parent.chmod(0o755)
        request_config["workspace"] = str(parent / "candidate")
        output = Path(request_config["output_directory"])
        output.mkdir(mode=0o700)

        async def check():
            trial = await bridge.Trial.create(bridge.build_trial_config(request_config, **trial_options(tmp_path)))
            environment = trial.agent_environment
            await environment.start(force_build=False)
            command = None
            try:
                values = bridge.clean_environment(
                    bridge.InferenceSettings(**request_config["policy"]), environment.control / "home"
                )
                for name in ("HOME", "HF_HOME", "HF_HUB_CACHE"):
                    monkeypatch.setenv(name, values[name])
                monkeypatch.setenv("RLVR_OUTPUT_DIR", str(output))
                command = CommandEnvironment(Path(request_config["workspace"]), command_timeout=10)
                assert Path(values["HF_HOME"]) in command.owner.protected_roots
                result = command.execute({"command": "printf private-home-ready"})
                assert result == {"returncode": 0, "output": "private-home-ready"}
            finally:
                if command is not None:
                    command.cleanup()
                await environment.stop(delete=True)

        asyncio.run(check())


def test_worker_failure_remains_incomplete_native_trial(request_config, tmp_path, worker, monkeypatch):
    original = bridge.asyncio.create_subprocess_exec

    async def fail(*argv, **kwargs):
        process = await original(*argv, **kwargs)
        process.returncode = 19
        return process

    monkeypatch.setattr(bridge.asyncio, "create_subprocess_exec", fail)
    with pytest.raises(RuntimeError, match="Harbor trial is incomplete"):
        asyncio.run(bridge.run_trial(request_config, **trial_options(tmp_path)))
    assert all(call[0]["operation"] == "episode" for call in worker)


def test_only_the_validated_manifest_path_reaches_trusted_workers(request_config, tmp_path, worker, monkeypatch):
    request_config["task_id"] = "deepselect-topk"
    manifest = str(tmp_path / "reference.json")
    monkeypatch.setenv("RLVR_REFERENCE_MANIFEST", manifest)
    checked = []

    def runtime(path):
        checked.append(path)
        return {
            "RLVR_REFERENCE_MANIFEST": manifest,
            "PYTHONPATH": "/private/reference-target",
            "FLASHINFER_WORKSPACE_BASE": "/private/reference-cache",
            "public_pythonpath": "/public/opencv-numpy",
        }

    monkeypatch.setattr(bridge, "load_reference_runtime", runtime)
    asyncio.run(bridge.run_trial(request_config, **trial_options(tmp_path)))
    assert checked == [manifest, manifest]
    for _, _, options in worker:
        assert options["env"]["RLVR_REFERENCE_MANIFEST"] == manifest
        assert "FLASHINFER_WORKSPACE_BASE" not in options["env"]
        assert "PYTHONPATH" not in options["env"]


def test_forced_kill_aborts_even_if_a_reward_was_recorded(request_config, tmp_path, worker, monkeypatch):
    original = bridge.HaloEnvironment.run_worker

    async def marked(environment, operation):
        response = await original(environment, operation)
        environment.forced_kill.write_text('{"cleanup_unverified": true}\n')
        return response

    monkeypatch.setattr(bridge.HaloEnvironment, "run_worker", marked)
    with pytest.raises(bridge.UnsafeWorkerTermination, match="abort this job"):
        asyncio.run(bridge.run_trial(request_config, **trial_options(tmp_path)))


def test_missing_artifact_is_not_a_successful_evaluation(request_config, tmp_path, worker, monkeypatch):
    async def fail_download(*args, **kwargs):
        raise OSError("synthetic storage failure")

    monkeypatch.setattr(bridge.HaloEnvironment, "download_file", fail_download)
    with pytest.raises(RuntimeError, match="preserve the eligible submission"):
        asyncio.run(bridge.run_trial(request_config, **trial_options(tmp_path)))


@pytest.mark.parametrize("field,value", [("seed", True), ("workspace", "relative"), ("operation", "grade")])
def test_invalid_worker_request_rejected(request_config, field, value):
    request_config[field] = value
    with pytest.raises(ValueError):
        bridge.validate_request(request_config)


def test_frozen_config_does_not_alias_request(request_config, tmp_path):
    config = bridge.build_trial_config(request_config, **trial_options(tmp_path))
    request_config["budget"]["actions"] = 999
    assert config.environment.kwargs["worker_request"]["budget"]["actions"] == 2
    request_config["policy"]["max_new_tokens"] = 65
    with pytest.raises(ValueError, match="token budgets"):
        bridge.validate_request(request_config)


def test_partial_policy_is_normalized_before_its_identity_is_frozen(request_config, tmp_path):
    expected = request_config["policy"].copy()
    request_config["policy"] = {key: expected[key] for key in ("cache_dir", "max_prompt_tokens", "max_new_tokens")}
    config = bridge.build_trial_config(request_config, **trial_options(tmp_path))
    assert config.environment.kwargs["worker_request"]["policy"] == expected
    assert config.agent.override_timeout_sec == request_config["budget"]["wall_seconds"] + 180 + 20


def test_public_network_and_generic_shell_are_rejected(request_config, tmp_path):
    async def check():
        config = bridge.build_trial_config(request_config, **trial_options(tmp_path))
        trial = await bridge.Trial.create(config)
        with pytest.raises(NotImplementedError, match="Generic shell"):
            await trial.agent_environment.exec("cat /root/.cache/huggingface/token", user="root")
        task_toml = Path(request_config["task_directory"]) / "task.toml"
        task_toml.write_text(task_toml.read_text().replace('"no-network"', '"public"'))
        with pytest.raises(ValueError, match="only static no-network"):
            await bridge.Trial.create(config)

    asyncio.run(check())


def test_timeout_requires_graceful_cleanup_or_fatal_marker(request_config, tmp_path, monkeypatch):
    signals = []
    monkeypatch.setattr(bridge, "TERMINATION_GRACE_SECONDS", 0.001)

    async def check():
        trial = await bridge.Trial.create(bridge.build_trial_config(request_config, **trial_options(tmp_path)))
        environment = trial.agent_environment
        await environment.start(force_build=False)

        class StuckProcess:
            pid = 123456
            returncode = None

            def __init__(self):
                self.exited = asyncio.Event()

            async def wait(self):
                await self.exited.wait()
                return self.returncode

        process = StuckProcess()

        def killpg(pid, sig):
            assert pid == process.pid
            signals.append(sig)
            if sig == signal.SIGKILL:
                process.returncode = -signal.SIGKILL
                process.exited.set()

        monkeypatch.setattr(bridge.os, "killpg", killpg)
        await environment._stop_worker(process)
        assert environment.forced_kill.is_file()
        assert json.loads(environment.forced_kill.read_text())["cleanup_unverified"]
        await environment.stop(delete=True)

    asyncio.run(check())
    assert signals == [signal.SIGTERM, signal.SIGKILL]


def test_path_only_cli_reads_all_private_launch_values_from_config(request_config, tmp_path, monkeypatch):
    request, output, config = (tmp_path / name for name in ("request.json", "response.json", "launch.json"))
    request.write_text(json.dumps(request_config))
    options = trial_options(tmp_path)
    config.write_text(
        json.dumps(
            {**options, "trials_dir": str(options["trials_dir"]), "request": str(request), "output": str(output)}
        )
    )
    seen = []

    async def run(document, values):
        seen.append((document, values))
        return {"synthetic_cli_test": True}

    monkeypatch.setattr(bridge, "_run_cli", run)
    monkeypatch.setattr(sys, "argv", ["harbor_bridge", "--config", str(config)])
    bridge.main()
    assert seen == [(request_config, options)]
    assert json.loads(output.read_text()) == {"synthetic_cli_test": True}


def test_sigterm_cancels_native_trial_and_runs_its_cleanup(monkeypatch):
    cleaned = []

    async def check():
        loop = asyncio.get_running_loop()

        def register(number, callback):
            assert number == signal.SIGTERM
            loop.call_soon(callback)

        async def trial(*args, **kwargs):
            try:
                await asyncio.Event().wait()
            finally:
                cleaned.append(True)

        monkeypatch.setattr(loop, "add_signal_handler", register)
        monkeypatch.setattr(loop, "remove_signal_handler", lambda number: True)
        monkeypatch.setattr(bridge, "run_trial", trial)
        with pytest.raises(asyncio.CancelledError):
            await bridge._run_cli({}, {})

    asyncio.run(check())
    assert cleaned == [True]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
