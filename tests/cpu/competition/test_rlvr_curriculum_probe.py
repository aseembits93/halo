"""Fixed curriculum probes require complete source-bound evidence without changing the production gate."""

import copy
import hashlib
import json
import os

import pytest

from competition.rlvr import curriculum_probe as probe
from competition.rlvr.training_tasks import CURRICULUM_TASKS, SEED_OFFSETS, VERSION, cases
from competition.rlvr.verifier_sources.bench_common.policy import check_source
from competition.rlvr.verifier_sources.bench_common.reporting import write_report


@pytest.fixture
def job(tmp_path, monkeypatch):
    directory = tmp_path / "job"
    directory.mkdir(mode=0o700)
    monkeypatch.setattr(probe.isolation, "ENDPOINT_READY", True)
    write_report(directory / "launch.json", {"source_revision": "a" * 40, "reservation_id": "b" * 32})
    write_report(
        directory / "runtime-probe.json", {"uname": {"nodename": os.uname().nodename}, "preflight_failures": []}
    )
    return directory


def result_for(task_id, variant):
    seed = probe.PROBE_SEEDS[task_id]
    source_hash = probe.STARTER_HASHES[task_id] if variant == "untouched" else probe.FIXTURE_HASHES[variant]
    return {
        "version": VERSION,
        "task_id": task_id,
        "seed": seed,
        "source_sha256": source_hash,
        "status": "complete",
        "policy_eligible": variant != "mutation",
        "timing_complete": False,
        "speed_bonus": 0.0,
        "cases": [
            {
                "id": case.id,
                "seed": seed + index + offset,
                "passed": variant == "correct",
                "policy_violation": variant == "mutation",
                "input_unchanged": variant != "mutation",
            }
            for index, case in enumerate(cases(task_id))
            for offset in SEED_OFFSETS
        ],
    }


def test_fixed_fixture_hashes_bind_authored_cuda_and_exact_untouched_starters():
    sources = probe.fixture_sources()
    assert set(sources) == set(CURRICULUM_TASKS)
    for task_id, variants in sources.items():
        assert set(variants) == set(probe.VARIANTS)
        for name, source in variants.items():
            expected = probe.STARTER_HASHES[task_id] if name == "untouched" else probe.FIXTURE_HASHES[name]
            assert hashlib.sha256(source).hexdigest() == expected
            assert check_source(source.decode()) == ["cuda_cpp"]
        assert b"INT64_MIN" in variants["untouched"]
        assert variants["correct"] != variants["untouched"]


@pytest.mark.parametrize("task_id", CURRICULUM_TASKS)
@pytest.mark.parametrize("variant", probe.VARIANTS)
def test_all_four_fixture_outcomes_require_complete_exact_ledgers(task_id, variant):
    score = probe.check_report(result_for(task_id, variant), task_id, variant)
    assert score["reward"] == (0.8 if variant == "correct" else 0)
    assert score["policy_eligible"] is (variant != "mutation")
    assert score["correctness_complete"]
    assert all(family["assessed"] == family["total"] == 16 for family in score["families"].values())


@pytest.mark.parametrize(
    "change", ["partial", "unexpected-pass", "unbound", "mutation-missed", "infra", "integer-bool"]
)
def test_probe_refuses_incomplete_or_contradictory_negative_evidence(change):
    variant = "mutation" if change == "mutation-missed" else "untouched"
    report = result_for("train-affine-int", variant)
    if change == "partial":
        report["cases"].pop()
    elif change == "unexpected-pass":
        report["cases"][0]["passed"] = True
    elif change == "unbound":
        report["source_sha256"] = "c" * 64
    elif change == "mutation-missed":
        report["cases"][0]["input_unchanged"] = True
    elif change == "integer-bool":
        report["cases"][0]["input_unchanged"] = 1
    else:
        report["status"] = "infrastructure_error"
    with pytest.raises(ValueError):
        probe.check_report(report, "train-affine-int", variant)


@pytest.mark.parametrize("change", ["runtime-failed", "other-host", "no-gate", "stale", "public-output"])
def test_bad_preflight_stops_before_any_fixture_executes(monkeypatch, job, change):
    runtime_path = job / "runtime-probe.json"
    runtime = json.loads(runtime_path.read_text())
    if change == "runtime-failed":
        runtime["preflight_failures"] = ["GPU occupied"]
    elif change == "other-host":
        runtime["uname"]["nodename"] = "another-host"
    elif change == "no-gate":
        monkeypatch.setattr(probe.isolation, "ENDPOINT_READY", False)
    elif change == "public-output":
        job.chmod(0o755)
    write_report(runtime_path, runtime)
    if change == "stale":
        os.utime(runtime_path, ns=(1, 1))

    def forbidden(*args, **kwargs):
        raise AssertionError("must not execute fixtures after failed preflight")

    monkeypatch.setattr(probe, "evaluate", forbidden)
    with pytest.raises((ValueError, RuntimeError)):
        probe.run(job)
    assert not (job / "curriculum-probe").exists()


def test_probe_uses_all_eight_protected_decks_and_never_mutates_gate(monkeypatch, job):
    sources = probe.fixture_sources()
    calls = []

    def evaluate(task_id, seed, implementation, result_path):
        assert probe.isolation.ENDPOINT_READY is True
        assert seed == probe.PROBE_SEEDS[task_id]
        source = implementation.read_bytes()
        variant = next(name for name, content in sources[task_id].items() if source == content)
        calls.append((task_id, variant))
        report = result_for(task_id, variant)
        write_report(result_path, report)
        return report

    monkeypatch.setattr(probe, "evaluate", evaluate)
    report = probe.run(job)
    assert calls == [(task, variant) for task in CURRICULUM_TASKS for variant in probe.VARIANTS]
    assert report["status"] == "passed" and report["production_endpoint_enabled"] is True
    assert not report["model_prompts_created"] and not report["training_corpus_created"]
    assert probe.isolation.ENDPOINT_READY is True
    saved = json.loads((job / "curriculum-probe/report.json").read_text())
    assert saved == report


def test_failed_fixture_aborts_remaining_probes_and_persists_failure(monkeypatch, job):
    calls = []

    def evaluate(task_id, seed, implementation, result_path):
        calls.append(task_id)
        report = result_for(task_id, "correct")
        saved = copy.deepcopy(report)
        saved["cases"].pop()
        write_report(result_path, saved)
        return report

    monkeypatch.setattr(probe, "evaluate", evaluate)
    with pytest.raises(ValueError, match="persisted"):
        probe.run(job)
    assert calls == ["train-affine-int"]
    report = json.loads((job / "curriculum-probe/report.json").read_text())
    assert report["status"] == "failed" and report["results"] == []
    assert probe.isolation.ENDPOINT_READY is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
