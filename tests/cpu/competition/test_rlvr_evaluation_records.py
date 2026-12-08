"""Synthetic protected evidence must agree with original scores and retain every check."""

import hashlib
from copy import deepcopy
from statistics import median

import pytest

from competition.rlvr.evaluation import EvaluationBudget, IncompleteEvaluation, freeze_plan, score_record
from competition.rlvr.evaluation_records import build_record, task_spec
from competition.rlvr.grading import invalid_artifact
from competition.rlvr.verifier_sources.bench_common.family_rewards import catalog, score
from competition.rlvr.verifier_sources.bench_common.rlvr_rewards import components
from competition.rlvr.verifier_sources.contour_bench.cases import performance_cases as contour_performance
from competition.rlvr.verifier_sources.contour_bench.reward import TIMER as CONTOUR_TIMER
from competition.rlvr.verifier_sources.contour_bench.reward import performance_gate as contour_gate
from competition.rlvr.verifier_sources.deepselect_bench.cases import performance_cases as topk_performance
from competition.rlvr.verifier_sources.deepselect_bench.reward import TIMER as TOPK_TIMER
from competition.rlvr.verifier_sources.deepselect_bench.reward import performance_gate as topk_gate


def protected_report(task, *, full=False, timed=False, slow=False):
    families = catalog(task)
    selected = next(iter(families.values()))
    ledger = [
        {"id": name, "seed": 42 + index + offset, "passed": full or family == selected, "policy_violation": False}
        for index, (name, family) in enumerate(families.items())
        for offset in (0, 104729)
    ]
    source = "# Synthetic accounting test fixture, never a benchmark result.\n"
    report = {
        "schema_version": 2,
        "grading_protocol": "full-deck-v1",
        "reward_version": "graded-v1",
        "profile": "full",
        "task": task,
        "seed": 42,
        "source_code": source,
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "status": "passed" if timed else "failed",
        "submission_policy": {"status": "passed"},
        "correctness": {
            "passed": sum(row["passed"] for row in ledger),
            "total": len(ledger),
            "attempted": len(ledger),
            "complete": True,
        },
        "correctness_cases": ledger,
        "cases": [],
        "timing_complete": timed,
        "performance_gate": None,
        "reward": 0,
    }
    if timed:
        deck, gate, timer = (
            (topk_performance(), topk_gate, TOPK_TIMER)
            if task == "deepselect-topk"
            else (contour_performance(), contour_gate, CONTOUR_TIMER)
        )
        rows = []
        for latency in (100.0, 200.0):
            group = []
            for index, case in enumerate(deck):
                value = 40.0 if slow and latency == 200 and index == 0 else latency
                samples = [value - 1, value + 1] * 15
                group.append(
                    {
                        **case.to_dict(),
                        "median_us": median(samples),
                        "min_us": min(samples),
                        "p95_us": max(samples),
                        "samples_us": samples,
                    }
                )
            rows.append(group)
        report["cases"] = rows[0]
        report["performance_gate"] = gate(*rows)
        report["reward"] = int(report["performance_gate"]["passed"])
        report["protocol"] = {"timer": timer, "warmup": 10, "repeats": 30}
    report["reward_components"] = components(report, task)
    report["rlvr_reward"] = report["reward_components"]["R"]
    return report


@pytest.fixture
def plan(tmp_path):
    artifacts = {}
    for policy in ("base", "trained"):
        artifacts[policy] = tmp_path / policy
        artifacts[policy].write_text(f"Synthetic {policy} identity")
    return freeze_plan(
        tasks={task: task_spec(task) for task in ("deepselect-topk", "opencv-contours")},
        seeds=[11, 42, 99],
        budget=EvaluationBudget(6, 8192, 4096, 24576, 180, 1800),
        config={"synthetic_fixture": True},
        artifacts=artifacts,
    )


def convert(report, plan):
    return build_record(
        report,
        plan=plan,
        policy="base",
        seed=42,
        source_sha256=None if report.get("source_is_sentinel") else report["source_sha256"],
        family_score=score(report, report["task"]),
    )


@pytest.mark.parametrize("task,count", [("deepselect-topk", 196), ("opencv-contours", 1156)])
def test_complete_case_repeats_and_balanced_partial_score_preserved(plan, task, count):
    report = protected_report(task)
    report["correctness_cases"].reverse()
    record = convert(report, plan)
    assert len(record["cases"]) == len({row["key"] for row in record["cases"]}) == count
    assert [(row["id"], row["seed"]) for row in record["cases"]] == [
        (row["id"], row["seed"]) for row in report["correctness_cases"]
    ]
    assert {row["repeat_index"] for row in record["cases"]} == {0, 1}
    assert score_record(record, plan["tasks"][task])["score"] == pytest.approx(0.8 / 3)
    assert record["plan_fingerprint"] == plan["fingerprint"]
    record["cases"][0]["passed"] = not record["cases"][0]["passed"]
    assert record["cases"][0]["passed"] != report["correctness_cases"][0]["passed"]


@pytest.mark.parametrize("task", ["deepselect-topk", "opencv-contours"])
@pytest.mark.parametrize("slow", [False, True])
def test_raw_timing_conversion_independently_matches_original_score(plan, task, slow):
    report = protected_report(task, full=True, timed=True, slow=slow)
    record = convert(report, plan)
    original, independent = score(report, task), score_record(record, plan["tasks"][task])
    assert independent["score"] == pytest.approx(original["score"])
    assert independent["S"] == pytest.approx(original["S"])
    assert independent["B"] == int(not slow)
    assert len(record["timings"]) == 6
    for row in record["timings"]:
        assert len(row["candidate"]["samples_us"]) == len(row["reference"]["samples_us"]) == 30
        assert row["candidate_seconds"] == pytest.approx(row["candidate"]["median_us"] / 1e6)
    if task == "deepselect-topk":
        assert "sample-ragged" not in plan["tasks"][task]["performance"]["scored_cases"]
    else:
        assert plan["tasks"][task]["performance"]["timing_contracts"] == {
            case.id: case.to_dict() for case in contour_performance()
        }


def test_invalid_artifact_keeps_zero_and_no_invented_case_outcomes(plan):
    report = invalid_artifact("deepselect-topk", 42, "missing_entrypoint")
    record = convert(report, plan)
    assert record["cases"] == [] and not record["correctness_complete"]
    assert record["error"] == "missing_entrypoint" and record["submission_policy"]["status"] == "not_established"
    assert record["family_score"]["C_family"] is None
    assert score_record(record, plan["tasks"][report["task"]])["score"] == 0


def test_policy_failure_retains_actual_assessed_checks(plan):
    report = protected_report("deepselect-topk")
    report["submission_policy"]["status"] = "failed"
    report["correctness_cases"][0]["policy_violation"] = True
    report["reward_components"] = components(report, report["task"])
    report["rlvr_reward"] = 0.0
    record = convert(report, plan)
    assert not record["policy_eligible"] and len(record["cases"]) == 196
    assert record["cases"][0]["policy_violation"]
    assert score_record(record, plan["tasks"][report["task"]])["score"] == 0


def test_failed_initialization_preserves_one_attempt_without_filling_the_deck(plan):
    report = protected_report("deepselect-topk")
    report["submission_policy"]["status"] = "not_established"
    report["correctness_cases"] = [{**report["correctness_cases"][0], "passed": False, "error": "invalid callable"}]
    report["correctness"] = {"passed": 0, "total": 196, "attempted": 1, "complete": False}
    report["reward_components"] = components(report, report["task"])
    report["rlvr_reward"] = 0.0
    record = convert(report, plan)
    assert len(record["cases"]) == 1 and record["cases"][0]["error"] == "invalid callable"
    assert record["family_score"]["C_family"] is None
    result = score_record(record, plan["tasks"][report["task"]])
    assert result["score"] == 0 and sum(row["assessed"] for row in result["families"].values()) == 1


@pytest.mark.parametrize("change", ["missing", "duplicate", "seed", "infrastructure"])
def test_corrupt_or_incomplete_ledgers_are_refused(plan, change):
    report = protected_report("deepselect-topk")
    if change == "missing":
        report["correctness_cases"].pop()
    elif change == "duplicate":
        report["correctness_cases"][1] = deepcopy(report["correctness_cases"][0])
    elif change == "seed":
        report["correctness_cases"][0]["seed"] += 1
    else:
        report["correctness_cases"][0]["error"] = "CUDA out of memory"
    error_type = IncompleteEvaluation if change in ("missing", "infrastructure") else ValueError
    with pytest.raises(error_type):
        build_record(report, plan=plan, policy="base", seed=42, source_sha256=report["source_sha256"])


@pytest.mark.parametrize(
    "change", ["ratio", "reference_missing", "samples", "metadata", "threshold", "median", "protocol"]
)
def test_gate_summaries_cannot_replace_complete_raw_timing_evidence(plan, change):
    report = protected_report("deepselect-topk", full=True, timed=True)
    gate = report["performance_gate"]
    if change == "ratio":
        gate["case_speedups"]["sample-rollout"] = 1.5
    elif change == "reference_missing":
        gate["baseline_cases"].pop()
    elif change == "samples":
        gate["baseline_cases"][0]["samples_us"].pop()
    elif change == "metadata":
        gate["baseline_cases"][0]["batch"] = 1
    elif change == "threshold":
        gate["thresholds"]["each_family"] = True
    elif change == "median":
        report["cases"][0]["median_us"] = 80.0
    else:
        report["protocol"]["repeats"] = 29
    # The original scorer accepts these: independent raw-evidence checks must not.
    assert score(report, "deepselect-topk")["score"] == 1.0
    with pytest.raises(ValueError):
        convert(report, plan)


def test_source_seed_and_stored_family_score_bindings_are_required(plan):
    report = protected_report("opencv-contours")
    with pytest.raises(ValueError, match="captured submission"):
        build_record(report, plan=plan, policy="base", seed=42, source_sha256="0" * 64)
    with pytest.raises(ValueError, match="input seed"):
        build_record(report, plan=plan, policy="base", seed=11, source_sha256=report["source_sha256"])
    stored = score(report, report["task"])
    stored["score"] = 1.0
    with pytest.raises(ValueError, match="Stored family score"):
        build_record(
            report, plan=plan, policy="base", seed=42, source_sha256=report["source_sha256"], family_score=stored
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
