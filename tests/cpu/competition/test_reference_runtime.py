"""Reference dependency selection and trusted activation never replace the Halo training stack."""

import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from packaging.requirements import Requirement

from competition.rlvr import reference_runtime as runtime
from competition.rlvr.reference_runtime import choose_provider, execute_trusted


def test_compatible_image_dependencies_are_reused():
    assert choose_provider(Requirement("cuda-core~=1.0"), {"cuda-core": "1.0.1"}) == ("image", "1.0.1")


def test_numpy_and_cutlass_are_isolated_when_pinned_reference_versions_differ():
    assert choose_provider(Requirement("numpy==2.2.6"), {"numpy": "2.4.6"}, True) == ("target", "2.2.6")
    assert choose_provider(Requirement("nvidia-cutlass-dsl>=4.8.0"), {"nvidia-cutlass-dsl": "4.4.2"}) == (
        "target",
        "4.8.0",
    )


@pytest.mark.parametrize("public", [False, True])
def test_reference_install_preserves_explicit_outer_uv_cache(monkeypatch, tmp_path, public):
    if sys.platform != "linux" or sys.version_info[:2] != (3, 12):
        pytest.skip("Reference installation requires the Linux Python3.12 image")
    target, output, manifest = tmp_path / "target", tmp_path / "output", tmp_path / "manifest.json"
    cache = tmp_path / "private-runtime/uv-cache"
    monkeypatch.setenv("UV_CACHE_DIR", str(cache))
    monkeypatch.setattr(runtime.os, "geteuid", lambda: 0)
    monkeypatch.setattr(runtime, "image_inventory", lambda: {})
    monkeypatch.setattr(runtime, "choose_provider", lambda *args: ("image", "synthetic-version"))
    if public:
        manifest.write_text('{"public":null}')
        monkeypatch.setattr(runtime, "load_reference_runtime", lambda manifest: {})

    def installer(command, **options):
        assert command[:3] == ["uv", "pip", "install"]
        assert options.get("env", os.environ)["UV_CACHE_DIR"] == str(cache)
        raise RuntimeError("Stop before executing the synthetic installer")

    monkeypatch.setattr(runtime.subprocess, "run", installer)
    previous = os.umask(0o077)
    try:
        with pytest.raises(RuntimeError, match="synthetic installer"):
            runtime.install(target, output, manifest, public=public)
    finally:
        os.umask(previous)


@pytest.mark.parametrize("requirement", ["torch>=2.12", "transformers>=99", "cuda-bindings>=99"])
def test_unreviewed_training_stack_replacement_is_refused(requirement):
    with pytest.raises(RuntimeError, match="no reviewed wheel"):
        choose_provider(
            Requirement(requirement), {"torch": "2.11.0+cu130", "transformers": "5.24.1", "cuda-bindings": "13.3.1"}
        )


@pytest.mark.parametrize(
    "module,arguments",
    [
        ("untrusted.module", ["--implementation", "reference", "--kind", "baseline"]),
        ("deepselect_bench.worker", ["--implementation", "/tmp/submission.py", "--kind", "baseline"]),
        ("deepselect_bench.worker", ["--implementation"]),
        ("deepselect_bench.worker", ["--implementation", "reference", "--kind", "agent"]),
        (
            "contour_bench.worker",
            ["--implementation", "reference", "--implementation=/tmp/submission.py"],
        ),
        (
            "deepselect_bench.worker",
            ["--implementation", "reference", "--kind", "baseline", "--kind=agent"],
        ),
    ],
)
def test_reference_launcher_refuses_candidate_modules_or_implementations(module, arguments):
    with pytest.raises(ValueError):
        execute_trusted("unused-manifest", module, arguments)


def test_grader_activates_before_importing_only_the_fixed_protected_supervisor(tmp_path, monkeypatch):
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "task": "deepselect-topk",
                "implementation": str(tmp_path / "candidate.py"),
                "output": str(tmp_path / "result.json"),
                "seed": 123456789,
                "transport": "cuda-ipc",
            }
        )
    )
    request.chmod(0o600)
    monkeypatch.setattr(runtime.os, "geteuid", lambda: 0)
    monkeypatch.setattr(runtime, "load_request", lambda path, tasks: None)
    events = []
    monkeypatch.setattr(runtime, "activate_reference_runtime", lambda manifest: events.append(("activate", manifest)))
    monkeypatch.setattr(
        runtime.runpy, "run_module", lambda module, **options: events.append(("run", module, list(sys.argv)))
    )
    monkeypatch.setattr(sys, "argv", [])
    runtime.execute_grader("/private/reference.json", request)
    assert events == [
        ("activate", "/private/reference.json"),
        ("run", "bench_common.graded_worker", ["bench_common.graded_worker", "--request", str(request)]),
    ]


@pytest.fixture
def public_target(monkeypatch):
    if sys.platform != "linux" or os.geteuid() != 0:
        pytest.skip("The reference runtime explicitly requires the root Linux image")
    with tempfile.TemporaryDirectory(prefix="halo-public-dependencies-", dir="/tmp") as temporary:
        parent = Path(temporary)
        parent.chmod(0o755)
        target = parent / "public"
        target.mkdir()
        providers = {}
        for name in ("numpy", "opencv-python-headless"):
            version = runtime.WHEELS[name][0]
            metadata = target / f"{name.replace('-', '_')}-{version}.dist-info"
            metadata.mkdir()
            (metadata / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n")
            (metadata / "METADATA").chmod(0o444)
            metadata.chmod(0o555)
            providers[name] = {"provider": "target", "version": version}
        library = target / "synthetic-library.so"
        library.write_bytes(b"Synthetic metadata and permissions fixture, never imported")
        library.chmod(0o444)
        target.chmod(0o555)
        monkeypatch.setattr(runtime, "image_inventory", lambda: {})
        yield (
            {
                "target": str(target),
                "kind": "public-opencv",
                "roots": list(runtime.PUBLIC_ROOTS),
                "providers": providers,
                "image_distributions": {},
            },
            library,
        )


@pytest.mark.parametrize("change", ["file_write", "symlink", "hidden_ancestor", "replacement_ancestor"])
def test_public_packages_reject_mutable_trees_and_inaccessible_or_replaceable_ancestors(public_target, change):
    report, library = public_target
    assert runtime.verify_target(report, public=True) == Path(report["target"])
    if change == "file_write":
        library.chmod(0o644)
    elif change == "symlink":
        library.with_name("alias").symlink_to(library)
    else:
        library.parent.parent.chmod(0o700 if change == "hidden_ancestor" else 0o777)
    with pytest.raises(ValueError, match="Public runtime"):
        runtime.verify_target(report, public=True)


def test_trusted_boot_environment_defers_reference_paths_and_drops_credentials(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "synthetic-private-token")
    monkeypatch.setenv("PYTHONPATH", "/untrusted/ambient")
    monkeypatch.setattr(
        runtime,
        "load_reference_runtime",
        lambda manifest: {
            "FLASHINFER_WORKSPACE_BASE": str(tmp_path),
            "RLVR_REFERENCE_MANIFEST": "/private/reference.json",
            "PYTHONPATH": "/private/reference-packages",
        },
    )
    environment = runtime.runtime_environment("/private/reference.json")
    assert environment["PYTHONPATH"] == str(Path(runtime.__file__).resolve().parents[2])
    assert environment["FLASHINFER_WORKSPACE_BASE"] == str(tmp_path)
    assert environment["RLVR_REFERENCE_MANIFEST"] == "/private/reference.json"
    assert "HF_TOKEN" not in environment and "/untrusted/ambient" not in environment.values()


@pytest.mark.parametrize("exit_code", [1, -9])
def test_failed_reference_phase_records_failure_and_stops_before_another_launch(monkeypatch, tmp_path, exit_code):
    commands = []
    monkeypatch.setattr(runtime, "runtime_environment", lambda manifest: {})
    monkeypatch.setattr(runtime, "load_reference_runtime", lambda manifest: {"public_pythonpath": "/public"})

    class FailedPhase:
        def wait(self, timeout):
            assert timeout > 0
            return exit_code

    def launch(command, **options):
        commands.append(command)
        return FailedPhase()

    monkeypatch.setattr(runtime.subprocess, "Popen", launch)
    output = tmp_path / "preflight"
    assert runtime.preflight(tmp_path / "manifest.json", output, 60) == 1
    assert len(commands) == 1
    assert commands[0][commands[0].index("--kind") + 1] == "topk"
    assert json.loads((output / "phases.json").read_text()) == [{"phase": "topk-smoke", "returncode": exit_code}]


@pytest.mark.parametrize("force_kill", [False, True])
@pytest.mark.parametrize("interruption", [SystemExit(143), subprocess.TimeoutExpired("reference", 60)])
def test_reference_cancellation_stops_and_reaps_the_child_before_aborting(
    monkeypatch, tmp_path, interruption, force_kill
):
    events = []
    monkeypatch.setattr(runtime, "runtime_environment", lambda manifest: {})
    monkeypatch.setattr(runtime, "load_reference_runtime", lambda manifest: {"public_pythonpath": None})

    class InterruptedPhase:
        waits = 0

        def wait(self, timeout):
            self.waits += 1
            if self.waits == 1:
                raise interruption
            events.append(("wait", timeout))
            if self.waits == 2 and force_kill:
                raise subprocess.TimeoutExpired("reference", timeout)
            return -signal.SIGKILL if force_kill else -signal.SIGTERM

        def terminate(self):
            events.append("terminate")

        def kill(self):
            events.append("kill")

    def launch(command, **options):
        events.append("launch")
        return InterruptedPhase()

    monkeypatch.setattr(runtime.subprocess, "Popen", launch)
    with pytest.raises(RuntimeError if force_kill else type(interruption)) as caught:
        runtime.preflight(tmp_path / "manifest.json", tmp_path / "preflight", 60)
    expected = ["launch", "terminate", ("wait", 15)]
    if force_kill:
        expected += ["kill", ("wait", 5)]
        assert "cleanup unverified" in str(caught.value)
    else:
        assert caught.value is interruption
    assert events == expected


def test_reference_entrypoint_defers_repeated_termination_until_cleanup_finishes(monkeypatch):
    previous = object()
    handlers = {signal.SIGTERM: previous}
    events = []

    def install_handler(number, handler):
        old, handlers[number] = handlers[number], handler
        return old

    def public_smoke(manifest, output):
        try:
            handlers[signal.SIGTERM](signal.SIGTERM, None)
        finally:
            events.append("cleanup")
            assert handlers[signal.SIGTERM] == signal.SIG_IGN

    monkeypatch.setattr(signal, "signal", install_handler)
    monkeypatch.setattr(runtime, "public_smoke", public_smoke)
    monkeypatch.setattr(sys, "argv", ["reference", "public-smoke", "--manifest", "/manifest", "--output", "/output"])
    with pytest.raises(SystemExit) as caught:
        runtime.main()
    assert caught.value.code == 143
    assert events == ["cleanup"] and handlers[signal.SIGTERM] is previous


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
