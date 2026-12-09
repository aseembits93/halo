"""Bootstrap pipeline configs bind private paths and run preflight before installation or execution."""

import json
import os
import stat
import subprocess

import pytest

from competition.rlvr import job_config


@pytest.fixture
def bootstrap(tmp_path, monkeypatch):
    if os.geteuid() != 0:
        pytest.skip("The job entry point requires the root Halo image")
    tmp_path.chmod(0o700)
    output = tmp_path / "job"
    output.mkdir(mode=0o700)
    launch = output / "launch.json"
    launch.write_text(json.dumps({"reservation_id": "a" * 32}))
    launch.chmod(0o600)
    monkeypatch.setenv("RLVR_OUTPUT_DIR", str(output))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_TOKEN", "synthetic-credential-not-for-config")
    return output, tmp_path / "hf"


@pytest.mark.parametrize("mode", ["training", "eval"])
def test_auto_config_uses_current_private_bootstrap_paths_and_fixed_plan(bootstrap, mode):
    output, home = bootstrap
    path, config = job_config.prepare_config(mode)
    expected = {
        "schema": 1,
        "plan": str(job_config.ROOT / "competition/rlvr" / f"{mode}_plan.json"),
        "cache_dir": str(home / "hub"),
        "output_directory": str(output / f"{mode}-pilot"),
        "launch_record": str(output / "launch.json"),
    }
    if mode == "eval":
        expected.update(
            input_record=str(output / "inputs.json"),
            runtime_directory=str(home.parent / "evaluation-runtime"),
            public_python_target="/tmp/halo-public-opencv",
        )
    assert config == expected and json.loads(path.read_text()) == expected
    assert path == output / f"{mode}-config.json"
    assert path.stat().st_uid == 0 and stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(home.stat().st_mode) == 0o700
    assert "synthetic-credential" not in path.read_text()
    with pytest.raises(FileExistsError):
        job_config.prepare_config(mode)


@pytest.mark.parametrize("change", ["public-output", "symlink-home", "relative-output"])
def test_auto_config_refuses_unsafe_bootstrap_directories(bootstrap, monkeypatch, change):
    output, home = bootstrap
    if change == "public-output":
        output.chmod(0o755)
    elif change == "symlink-home":
        home.symlink_to(output)
    else:
        monkeypatch.setenv("RLVR_OUTPUT_DIR", "relative-output")
    with pytest.raises(ValueError):
        job_config.prepare_config("training")
    assert not (output / "training-config.json").exists()


def test_explicit_configuration_is_preserved_without_bootstrap_environment(bootstrap, monkeypatch):
    output, home = bootstrap
    path, expected = job_config.prepare_config("eval")
    before = path.read_bytes()
    monkeypatch.delenv("RLVR_OUTPUT_DIR")
    monkeypatch.delenv("HF_HOME")
    assert job_config.prepare_config("eval", path) == (path, expected)
    assert path.read_bytes() == before and home.is_dir()


@pytest.mark.parametrize("fail_probe", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_probe_precedes_mini_install_and_pipeline_exec(bootstrap, monkeypatch, fail_probe, explicit):
    output, home = bootstrap
    events = []
    path = None
    if explicit:
        path, _ = job_config.prepare_config("training")
        home.rmdir()
        monkeypatch.delenv("RLVR_OUTPUT_DIR")
        monkeypatch.delenv("HF_HOME")

    def launch(command, **options):
        assert options == {"cwd": job_config.ROOT, "check": True}
        events.append(command)
        if fail_probe:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(job_config.subprocess, "run", launch)
    monkeypatch.setattr(job_config.os, "chdir", lambda path: None)
    monkeypatch.setattr(job_config.os, "execv", lambda executable, command: events.append(command))
    if fail_probe:
        with pytest.raises(subprocess.CalledProcessError):
            job_config.run("training", path)
        assert len(events) == 1
    else:
        job_config.run("training", path)
        assert events[1] == ["uv", "--no-config", "pip", "install", "--system", "--no-deps", "mini-swe-agent==2.4.6"]
        assert events[2] == [
            job_config.sys.executable,
            "-m",
            "competition.rlvr.training_pipeline",
            "--config",
            str(output / "training-config.json"),
        ]
    assert events[0] == [
        job_config.sys.executable,
        "-m",
        "competition.rlvr.runtime_probe",
        "--scratch",
        str(home),
        "--output",
        str(output / "runtime-probe.json"),
    ]


@pytest.mark.parametrize("mode", ["training-scaffolded", "eval-scaffolded"])
def test_scaffolded_entry_points_select_new_study_without_changing_original_defaults(bootstrap, mode):
    output, home = bootstrap
    path, config = job_config.prepare_config(mode)
    assert path == output / f"{mode}-config.json"
    assert config["schema"] == 1 and config["cache_dir"] == str(home / "hub")
    assert config["launch_record"] == str(output / "launch.json")
    if mode == "training-scaffolded":
        assert config["plan"] == str(job_config.ROOT / "competition/rlvr/training_plan_scaffolded.json")
        assert config["output_directory"] == str(output / "scaffolded-pilot")
        assert "training_selection" not in config
    else:
        assert config["plan"] == str(job_config.ROOT / "competition/rlvr/eval_plan.json")
        assert config["training_selection"] == str(job_config.ROOT / "competition/rlvr/eval_training_selection.json")
        assert config["output_directory"] == str(output / "eval-scaffolded")
        assert config["input_record"] == str(output / "inputs.json")
    assert json.loads(path.read_text()) == config
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert job_config.prepare_config(mode, path) == (path, config)
    legacy_mode = mode.split("-", 1)[0]
    _, original = job_config.prepare_config(legacy_mode)
    assert original["plan"] == str(job_config.ROOT / "competition/rlvr" / f"{legacy_mode}_plan.json")
    assert original["output_directory"] == str(output / f"{legacy_mode}-pilot")
    assert "training_selection" not in original


@pytest.mark.parametrize("mode", ["training-scaffolded", "eval-scaffolded"])
def test_scaffolded_wrapper_rejects_an_explicit_original_study_configuration(bootstrap, mode):
    original_mode = mode.split("-", 1)[0]
    path, _ = job_config.prepare_config(original_mode)
    with pytest.raises(ValueError, match="scaffolded|Scaffolded"):
        job_config.prepare_config(mode, path)


@pytest.mark.parametrize("mode", ["training-scaffolded", "eval-scaffolded"])
def test_scaffolded_modes_reuse_the_existing_pipeline_modules(bootstrap, monkeypatch, mode):
    output, _ = bootstrap
    events = []
    monkeypatch.setattr(job_config.subprocess, "run", lambda command, **kwargs: events.append(command))
    monkeypatch.setattr(job_config.os, "chdir", lambda path: None)
    monkeypatch.setattr(job_config.os, "execv", lambda executable, command: events.append(command))
    job_config.run(mode)
    assert events[-1] == [
        job_config.sys.executable,
        "-m",
        f"competition.rlvr.{mode.split('-', 1)[0]}_pipeline",
        "--config",
        str(output / f"{mode}-config.json"),
    ]
    assert events[0][2] == "competition.rlvr.runtime_probe"


@pytest.mark.parametrize("mode", ["training-corrected", "eval-corrected"])
def test_corrected_entrypoints_require_the_new_plan_or_selection_without_changing_v1(bootstrap, mode):
    output, _ = bootstrap
    path, config = job_config.prepare_config(mode)
    if mode == "training-corrected":
        assert config["plan"] == str(job_config.ROOT / "competition/rlvr/training_plan_corrected.json")
        assert config["output_directory"] == str(output / "corrected-pilot")
        assert "training_selection" not in config
    else:
        assert config["plan"] == str(job_config.ROOT / "competition/rlvr/eval_plan.json")
        assert config["training_selection"] == str(
            job_config.ROOT / "competition/rlvr/eval_training_selection_corrected.json"
        )
        assert config["output_directory"] == str(output / "eval-corrected")
    assert job_config.prepare_config(mode, path) == (path, config)
    previous_mode = mode.replace("corrected", "scaffolded")
    previous, _ = job_config.prepare_config(previous_mode)
    with pytest.raises(ValueError):
        job_config.prepare_config(mode, previous)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
