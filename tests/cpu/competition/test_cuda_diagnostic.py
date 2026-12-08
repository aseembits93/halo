"""Diagnostic capability failures do not block independent trusted training."""

import json

import pytest

from competition.rlvr import cuda_diagnostic


def test_missing_landlock_records_host_and_skips_comparisons(tmp_path, monkeypatch):
    destination = tmp_path / "cuda-diagnostic.json"
    monkeypatch.setattr("sys.argv", ["cuda_diagnostic", "--output", str(destination)])
    monkeypatch.setattr(cuda_diagnostic.os, "geteuid", lambda: 0)

    def unavailable():
        raise RuntimeError("Landlock ABI >= 3 is required; query returned -1, errno=38")

    def unexpected(*args, **kwargs):
        pytest.fail("No comparison may run without Landlock")

    monkeypatch.setattr(cuda_diagnostic, "require_landlock_abi", unavailable)
    monkeypatch.setattr(cuda_diagnostic, "run_mode", unexpected)
    monkeypatch.setattr(cuda_diagnostic, "device_inventory", unexpected)
    assert cuda_diagnostic.main() == 0
    report = json.loads(destination.read_text())
    assert report["comparisons_not_run"] is True
    assert report["landlock_abi"] is None
    assert report["capability_failure"]["type"] == "RuntimeError"
    assert "errno=38" in report["capability_failure"]["message"]
    assert report["results"] == []
    assert report["uname"]["release"]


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
