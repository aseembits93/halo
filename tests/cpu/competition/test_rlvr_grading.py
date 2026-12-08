"""Original case ledgers, reward gates and the trusted capture-to-grade boundary."""

import hashlib
import json
import tomllib
from pathlib import Path

import pytest

from competition.rlvr import grading
from competition.rlvr.staging import SOURCE_ROOT, TASKS, stage_tasks
from competition.rlvr.verifier_sources.bench_common.family_rewards import catalog, score
from competition.rlvr.verifier_sources.bench_common.reporting import write_report
from competition.rlvr.verifier_sources.bench_common.rlvr_rewards import TOTALS, components
from competition.rlvr.verifier_sources.contour_bench.cases import correctness_cases as contour_cases
from competition.rlvr.verifier_sources.contour_bench.cases import performance_cases as contour_performance
from competition.rlvr.verifier_sources.contour_bench.reward import performance_gate as contour_gate
from competition.rlvr.verifier_sources.deepselect_bench.cases import correctness_cases as topk_cases
from competition.rlvr.verifier_sources.deepselect_bench.cases import performance_cases as topk_performance
from competition.rlvr.verifier_sources.deepselect_bench.reward import performance_gate as topk_gate


def complete_report(task, families=(), source="", seed=31415):
    ledger = [
        {"id": name, "seed": seed + index + offset, "passed": family in families, "policy_violation": False}
        for index, (name, family) in enumerate(catalog(task).items())
        for offset in (0, 104729)
    ]
    report = {
        "task": task,
        "seed": seed,
        "grading_protocol": "full-deck-v1",
        "reward_version": "graded-v1",
        "profile": "full",
        "source_code": source,
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "status": "failed",
        "submission_policy": {"status": "passed"},
        "correctness": {
            "passed": sum(row["passed"] for row in ledger),
            "total": TOTALS[task],
            "attempted": len(ledger),
            "complete": True,
        },
        "correctness_cases": ledger,
        "timing_complete": False,
        "performance_gate": None,
        "reward": 0,
    }
    report["reward_components"] = components(report, task)
    report["rlvr_reward"] = report["reward_components"]["R"]
    return report


@pytest.mark.parametrize(
    ("task", "deck", "counts"),
    [
        (
            "deepselect-topk",
            topk_cases,
            {"contract_edges": 32, "production_shapes": 6, "production_distributions": 60},
        ),
        (
            "opencv-contours",
            contour_cases,
            {"micro_topologies": 512, "structure_and_edges": 48, "production_shapes": 18},
        ),
    ],
)
def test_original_full_deck_order_and_family_denominators(task, deck, counts):
    families = catalog(task)
    assert list(families) == [case.id for case in deck()]
    assert {name: sum(value == name for value in families.values()) for name in counts} == counts
    assert len(deck()) * 2 == TOTALS[task]


def test_partial_contour_reward_keeps_original_family_and_raw_scores_distinct():
    report = complete_report("opencv-contours", ["micro_topologies"])
    result = score(report, "opencv-contours")
    assert result["score"] == pytest.approx(0.8 / 3)
    assert result["training_reward"] == pytest.approx(0.8 * 1024 / 1156)
    assert result["S"] == result["B"] == 0


@pytest.mark.parametrize("change", ["missing", "duplicate", "wrong_seed", "infrastructure"])
def test_ledger_corruption_never_becomes_a_reward(change):
    report = complete_report("deepselect-topk")
    if change == "missing":
        report["correctness_cases"].pop()
    elif change == "duplicate":
        report["correctness_cases"][1] = dict(report["correctness_cases"][0])
    elif change == "wrong_seed":
        report["correctness_cases"][0]["seed"] += 1
    else:
        report["correctness_cases"][0]["error"] = "CUDA out of memory"
    with pytest.raises(ValueError):
        score(report, "deepselect-topk")


def test_original_topk_gate_times_six_cases_but_scores_five_dense_cases():
    candidate = [{**case.to_dict(), "median_us": 1.0} for case in topk_performance()]
    baseline = [{**case.to_dict(), "median_us": 2.0} for case in topk_performance()]
    candidate[-1]["median_us"] = 1e6  # Ragged is a recorded timing diagnostic, never a scored dense case.
    gate = topk_gate(candidate, baseline)
    assert len(gate["case_speedups"]) == 5 and gate["passed"]
    assert gate["thresholds"] == {"dense_geomean": 1.1, "each_family": 1.0, "each_dense_case": 0.5}
    candidate[0]["median_us"] = 5.0
    assert not topk_gate(candidate, baseline)["passed"]


def test_original_contour_gate_preserves_six_cases_and_thresholds():
    candidate = [{**case.to_dict(), "median_us": 1.0} for case in contour_performance()]
    baseline = [{**case.to_dict(), "median_us": 2.0} for case in contour_performance()]
    gate = contour_gate(candidate, baseline)
    assert len(gate["case_speedups"]) == 6 and gate["passed"]
    assert gate["thresholds"] == {"geomean": 1.2, "each_case": 0.5}
    with pytest.raises(ValueError, match="complete scored deck"):
        contour_gate(candidate[:-1], baseline)


def test_task_staging_preserves_original_bytes_and_declares_native_bridge(tmp_path):
    output = tmp_path / "tasks"
    report = stage_tasks(output)
    for task, entrypoint in TASKS.items():
        staged, original = output / task, SOURCE_ROOT / task
        assert (staged / "instruction.md").read_bytes() == (original / "instruction.md").read_bytes()
        assert (staged / "starter.py").read_bytes() == (original / "environment/starter.py.txt").read_bytes()
        assert (staged / "original_task.toml").read_bytes() == (original / "original_task.toml").read_bytes()
        config = tomllib.loads((staged / "task.toml").read_text())
        assert config["schema_version"] == "1.4" and config["environment"]["gpus"] == 1
        assert config["verifier"]["environment_mode"] == "shared"
        assert all(config[section]["network_mode"] == "no-network" for section in ("environment", "agent", "verifier"))
        assert report["tasks"][task]["entrypoint"] == entrypoint
        assert "exit 2" in (staged / "tests/test.sh").read_text()
        assert not any((staged / name).exists() for name in ("cases.py", "reference.py", "reward.txt"))
    with pytest.raises(FileExistsError):
        stage_tasks(output)


@pytest.fixture
def captured(tmp_path):
    output = tmp_path / "episode"
    output.mkdir(mode=0o700)
    source = "def topk(x, k):\n    return None\n"
    submission = output / "submission.py"
    submission.write_text(source)
    capture = {
        "status": "eligible",
        "path": str(submission),
        "entrypoint": "topk",
        "sha256": hashlib.sha256(source.encode()).hexdigest(),
        "bytes": len(source.encode()),
    }
    (output / "captured.json").write_text(json.dumps(capture))
    return {
        "schema": 1,
        "operation": "grade",
        "task_id": "deepselect-topk",
        "seed": 31415,
        "output_directory": str(output),
    }


def test_invalid_capture_retains_zero_score_without_inventing_case_results(captured):
    output = Path(captured["output_directory"])
    (output / "captured.json").write_text(json.dumps({"status": "policy_failure", "reason": "missing_entrypoint"}))
    response = grading.grade_submission(captured)
    assert response["rewards"] == {"reward": 0.0}
    assert response["graded_result"]["correctness_cases"] == []
    assert response["family_score"]["C_family"] is None


def test_changed_trusted_capture_is_an_error_before_grader_launch(captured):
    output = Path(captured["output_directory"])
    (output / "submission.py").write_text("def topk(x, k):\n    return True\n")
    with pytest.raises(ValueError, match="changed"):
        grading.grade_submission(captured)
    assert not (output / "grading").exists()


@pytest.mark.parametrize("infrastructure", [False, True])
def test_protected_report_is_independently_scored_and_infrastructure_is_unresolved(
    captured, monkeypatch, infrastructure
):
    def run(task, seed, submission, directory):
        report = complete_report(task, ["contract_edges"], submission.read_text(), seed)
        if infrastructure:
            report["status"] = "infrastructure_error"
        write_report(directory / "result.json", report)

    monkeypatch.setattr(grading, "_run_grader", run)
    if infrastructure:
        with pytest.raises(ValueError, match="infrastructure"):
            grading.grade_submission(captured)
        directory = Path(captured["output_directory"]) / "grading"
        assert (directory / "infrastructure.json").exists()
        assert not (directory / "response.json").exists()
    else:
        response = grading.grade_submission(captured)
        assert response["rewards"]["reward"] == pytest.approx(0.8 / 3)
        assert response["graded_result"]["correctness"]["attempted"] == 196


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
