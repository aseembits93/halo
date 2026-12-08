"""Diagnostic capability failures do not block independent trusted training."""

import json

import pytest

from competition.rlvr import cuda_diagnostic


def test_missing_landlock_records_host_and_skips_only_landlock_comparisons(tmp_path, monkeypatch):
    destination = tmp_path / "cuda-diagnostic.json"
    monkeypatch.setenv("HF_TOKEN", "private-token-must-not-appear")
    monkeypatch.setenv("LD_PRELOAD", "private-preload-value-must-not-appear")
    monkeypatch.setattr("sys.argv", ["cuda_diagnostic", "--output", str(destination)])
    monkeypatch.setattr(cuda_diagnostic.os, "geteuid", lambda: 0)

    def unavailable():
        raise RuntimeError("Landlock ABI >= 3 is required; query returned -1, errno=38")

    def fixed_probe(mode, *args, **kwargs):
        assert mode not in ("uid-landlock", "uid-both")
        return {"mode": mode, "trace": False, "returncode": 0, "output": "Fixed CUDA probe completed\n"}

    monkeypatch.setattr(cuda_diagnostic, "require_landlock_abi", unavailable)
    monkeypatch.setattr(cuda_diagnostic, "run_mode", fixed_probe)
    monkeypatch.setattr(cuda_diagnostic, "device_inventory", lambda: [])
    monkeypatch.setattr(cuda_diagnostic.shutil, "which", lambda name: None)
    assert cuda_diagnostic.main() == 0
    report = json.loads(destination.read_text())
    assert report["comparisons_not_run"] is False
    assert report["landlock_abi"] is None
    assert report["capability_failure"]["type"] == "RuntimeError"
    assert "errno=38" in report["capability_failure"]["message"]
    assert [row["mode"] for row in report["results"]] == ["root-image", "root-fixed", "uid", "uid-seccomp"]
    assert report["skipped_modes"] == ["uid-landlock", "uid-both"]
    assert report["uname"]["release"]
    assert {"HF_TOKEN", "LD_PRELOAD"} <= set(report["environment_variable_names"])
    assert "LD_PRELOAD" in report["root_image_omitted_environment_names"]
    assert "private-token-must-not-appear" not in destination.read_text()
    assert "private-preload-value-must-not-appear" not in destination.read_text()


def test_failed_fixed_cuda_probes_keep_the_diagnostic_successful(tmp_path, monkeypatch):
    destination = tmp_path / "cuda-diagnostic.json"
    monkeypatch.setattr("sys.argv", ["cuda_diagnostic", "--output", str(destination)])
    monkeypatch.setattr(cuda_diagnostic.os, "geteuid", lambda: 0)
    monkeypatch.setattr(cuda_diagnostic, "require_landlock_abi", lambda: 3)
    monkeypatch.setattr(cuda_diagnostic, "device_inventory", lambda: [])
    monkeypatch.setattr(cuda_diagnostic.shutil, "which", lambda name: None)
    monkeypatch.setattr(
        cuda_diagnostic,
        "run_mode",
        lambda mode, *args, **kwargs: {"mode": mode, "trace": False, "returncode": 1, "output": "CUDA unavailable\n"},
    )
    assert cuda_diagnostic.main() == 0
    report = json.loads(destination.read_text())
    assert report["comparisons_not_run"] is False
    assert report["capability_failure"] is None
    assert [row["mode"] for row in report["results"]] == list(cuda_diagnostic.MODES)
    assert all(row["returncode"] == 1 for row in report["results"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
