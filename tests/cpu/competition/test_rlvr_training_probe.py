"""Trusted fixture validation cannot bypass prerequisite evidence or hide failed grader checks."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from competition.rlvr import training_probe as probe
from competition.rlvr.training_tasks import SEED_OFFSETS, VERSION, cases, stage_training_tasks
from competition.rlvr.verifier_sources.bench_common.policy import check_source
from competition.rlvr.verifier_sources.bench_common.reporting import write_report


@pytest.fixture
def prerequisites(tmp_path):
    root = tmp_path / "job"
    root.mkdir(mode=0o700)
    write_report(root / "launch.json", {"reservation_id": "a" * 32, "source_revision": "b" * 40})
    write_report(root / "runtime-probe.json", {"uname": {"nodename": os.uname().nodename}, "preflight_failures": []})
    write_report(
        root / "cuda-ipc-probe.json",
        {
            "status": "passed",
            "fixed_trusted_probe": True,
            "mapped": True,
            "values_correct": True,
            "input_unchanged": True,
            "returncode": 0,
        },
    )
    write_report(
        root / "portable-probe.json",
        {
            "status": "passed",
            "uid_cleanup_verified": True,
            "counter_restoration_verified": True,
            "reports": [{"privacy_checks": list(range(16))}, {"kernel_correct": True, "sum": 64}],
        },
    )
    (root / "phases.jsonl").write_text('{"phase":"cuda-ipc","exit_code":0}\n{"phase":"portable","exit_code":0}\n')
    return root


def result_for(task_id, variant):
    seed = probe.PROBE_SEEDS[task_id]
    rows = []
    for index, case in enumerate(cases(task_id)):
        empty = case.shape[0] == 0 if task_id == "train-row-sum" else 0 in case.shape
        for offset in SEED_OFFSETS:
            rows.append(
                {
                    "id": case.id,
                    "seed": seed + index + offset,
                    "passed": variant == "correct" or (variant == "wrong" and empty),
                    "policy_violation": variant == "mutation",
                    "input_unchanged": variant != "mutation",
                }
            )
    return {
        "version": VERSION,
        "task_id": task_id,
        "seed": seed,
        "status": "complete",
        "source_sha256": probe.FIXTURE_HASHES[variant],
        "cases": rows,
        "policy_eligible": variant != "mutation",
        "timing_complete": False,
        "speed_bonus": 0.0,
    }


def test_authored_fixture_and_exact_constant_variants_remain_hash_pinned():
    sources = probe.fixture_sources()
    assert {name: hashlib.sha256(source).hexdigest() for name, source in sources.items()} == probe.FIXTURE_HASHES
    assert len(set(sources.values())) == 3
    for index, (name, source) in enumerate(sources.items()):
        assert source.replace(f"PROBE_MODE = {index}\n".encode(), b"PROBE_MODE = 0\n") == sources["correct"]
        assert check_source(source.decode()) == ["cuda_cpp"]


def test_validation_solutions_are_not_staged_in_model_task_packages(tmp_path):
    output = tmp_path / "tasks"
    staged = stage_training_tasks(output)
    assert not any("validation_fixtures" in name for name in staged["files"])
    assert all(b"halo_training_verifier_fixture_v1" not in (output / name).read_bytes() for name in staged["files"])


def test_final_same_job_prerequisites_are_hashed(prerequisites):
    report = probe.verify_prerequisites(prerequisites)
    assert report["nodename"] == os.uname().nodename and report["reservation_id"] == "a" * 32
    assert set(report["sha256"]) == {
        "launch.json",
        "runtime-probe.json",
        "cuda-ipc-probe.json",
        "portable-probe.json",
        "phases.jsonl",
    }


@pytest.mark.parametrize(
    "change", ["different-job", "missing-cleanup", "ipc-failure", "failed-phase", "duplicate-phase", "stale"]
)
def test_missing_stale_or_failed_prerequisites_cannot_enable_fixture_execution(prerequisites, change):
    if change == "different-job":
        path = prerequisites / "runtime-probe.json"
        report = json.loads(path.read_text())
        report["uname"]["nodename"] = "a-different-HF-job"
        write_report(path, report)
    elif change == "missing-cleanup":
        path = prerequisites / "portable-probe.json"
        report = json.loads(path.read_text())
        report.pop("uid_cleanup_verified")
        write_report(path, report)
    elif change == "ipc-failure":
        path = prerequisites / "cuda-ipc-probe.json"
        report = json.loads(path.read_text())
        report["mapped"] = False
        write_report(path, report)
    elif change == "failed-phase":
        (prerequisites / "phases.jsonl").write_text(
            '{"phase":"cuda-ipc","exit_code":0}\n{"phase":"portable","exit_code":1}\n'
        )
    elif change == "duplicate-phase":
        with (prerequisites / "phases.jsonl").open("a") as destination:
            destination.write('{"phase":"portable","exit_code":0}\n')
    else:
        os.utime(prerequisites / "portable-probe.json", ns=(1, 1))
    with pytest.raises(ValueError):
        probe.verify_prerequisites(prerequisites)


@pytest.mark.parametrize("task_id", probe.TASKS)
@pytest.mark.parametrize("variant", probe.FIXTURE_HASHES)
def test_full_positive_and_negative_ledgers_have_the_exact_expected_reward(task_id, variant):
    report = result_for(task_id, variant)
    scored = probe.check_report(report, task_id, variant)
    assert scored["correctness_complete"]
    if variant == "correct":
        assert scored["reward"] == 0.8
    elif variant == "mutation":
        assert scored["reward"] == 0 and not scored["policy_eligible"]
    else:
        assert scored["reward"] == pytest.approx(0.8 * (2 if task_id == "train-row-sum" else 4) / 48)


@pytest.mark.parametrize("change", ["infra", "missing-case", "unexpected-pass", "missed-mutation"])
def test_probe_never_turns_fixture_or_infrastructure_failures_into_validation_success(change):
    variant = "mutation" if change == "missed-mutation" else "wrong"
    report = result_for("train-row-sum", variant)
    if change == "infra":
        report["status"] = "infrastructure_error"
    elif change == "missing-case":
        report["cases"].pop()
    elif change == "unexpected-pass":
        report["cases"][-1]["passed"] = True
    else:
        report["cases"][0]["input_unchanged"] = True
    with pytest.raises(ValueError):
        probe.check_report(report, "train-row-sum", variant)


def test_process_local_gate_is_restored_after_an_error(monkeypatch, tmp_path):
    monkeypatch.setattr(probe.isolation, "ENDPOINT_READY", False)
    paths = {}
    for name, source in probe.fixture_sources().items():
        path = tmp_path / f"{name}.py"
        path.write_bytes(source)
        paths[name] = path
    with pytest.raises(RuntimeError, match="controlled failure"):
        with probe._trusted_fixture_gate(paths):
            assert probe.isolation.ENDPOINT_READY is True
            raise RuntimeError("controlled failure")
    assert probe.isolation.ENDPOINT_READY is False
    paths["wrong"].write_text("arbitrary code")
    with pytest.raises(ValueError, match="hash-pinned"):
        with probe._trusted_fixture_gate(paths):
            raise AssertionError("must not enter")
    assert probe.isolation.ENDPOINT_READY is False


def test_fixed_probe_invokes_only_the_six_pinned_full_decks_and_restores_gate(monkeypatch, prerequisites):
    calls = []
    monkeypatch.setattr(probe.isolation, "ENDPOINT_READY", False)

    def evaluate(task_id, seed, implementation, result_path):
        assert probe.isolation.ENDPOINT_READY is True
        assert seed == probe.PROBE_SEEDS[task_id]
        digest = hashlib.sha256(Path(implementation).read_bytes()).hexdigest()
        variant = next(name for name, expected in probe.FIXTURE_HASHES.items() if digest == expected)
        calls.append((task_id, variant))
        report = result_for(task_id, variant)
        write_report(result_path, report)
        return report

    monkeypatch.setattr(probe, "evaluate", evaluate)
    report = probe.run(prerequisites)
    assert calls == [(task, variant) for task in probe.TASKS for variant in probe.FIXTURE_HASHES]
    assert report["status"] == "passed" and report["production_endpoint_enabled"] is False
    assert not report["model_prompts_created"] and not report["training_corpus_created"]
    assert probe.isolation.ENDPOINT_READY is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
