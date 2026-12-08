"""Paired scoring must preserve complete evidence, balanced weights and frozen policies."""

from copy import deepcopy

import pytest

from competition.rlvr.evaluation import (
    EvaluationBudget,
    IncompleteEvaluation,
    freeze_plan,
    score_record,
    summarize,
    verify_frozen,
)


@pytest.fixture
def deck():
    return {
        "families": {"edges": ["edge-0"], "production": ["prod-0", "prod-1", "prod-2"]},
        "performance": {
            "timed_cases": ["dense-0", "dense-1", "ragged"],
            "scored_cases": ["dense-0", "dense-1"],
            "geomean_floor": 1.1,
            "case_floor": 0.5,
            "family_floors": {"sampler": {"cases": ["dense-0", "dense-1"], "floor": 1.0}},
        },
    }


@pytest.fixture
def frozen(tmp_path, deck):
    base, trained = tmp_path / "base", tmp_path / "trained"
    base.write_bytes(b"base identity")
    trained.write_bytes(b"trained weights")
    artifacts = {"base": base, "trained": trained}
    budget = EvaluationBudget(6, 8192, 4096, 24576, 180, 1200)
    config = {"harness": "mini-swe-agent", "version": "2.4.6"}
    small = deepcopy(deck)
    small["families"]["production"] = ["prod-0"]
    plan = freeze_plan(
        tasks={"large": deck, "small": small},
        seeds=[19, 3, 11],
        budget=budget,
        config=config,
        artifacts=artifacts,
    )
    return plan, budget, config, artifacts


def build_record(spec, passed=(), **kwargs):
    record = {
        "status": "complete",
        "policy_eligible": True,
        "timing_complete": False,
        "original_reward": 0,
        "cases": [
            {"key": key, "passed": key in passed, "policy_violation": False}
            for group in spec["families"].values()
            for key in group
        ],
        "timings": [],
    }
    return {**record, **kwargs}


def build_results(plan):
    return [
        dict(
            build_record(plan["tasks"][entry["task"]]),
            **entry,
            plan_fingerprint=plan["fingerprint"],
            policy_sha256=plan["artifacts"][entry["policy"]],
        )
        for entry in plan["entries"]
    ]


def test_shared_budget_and_alternating_order(frozen):
    plan, budget, config, artifacts = frozen
    assert len(plan["entries"]) == 12
    assert [row["policy"] for row in plan["entries"][:6]] == [
        "base",
        "trained",
        "trained",
        "base",
        "trained",
        "base",
    ]
    verify_frozen(plan, budget=budget, config=config, artifacts=artifacts)
    for field in ("max_actions", "max_episode_tokens", "temperature"):
        altered = dict(plan["budget"])
        altered[field] += 1
        with pytest.raises(ValueError, match="budgets"):
            verify_frozen(plan, budget=EvaluationBudget(**altered), config=config, artifacts=artifacts)


@pytest.mark.parametrize("seeds", [[1, 2], [1, 1, 2], [True, 2, 3], [-1, 2, 3]])
def test_insufficient_or_reused_seeds_rejected(frozen, seeds):
    plan, budget, config, artifacts = frozen
    with pytest.raises(ValueError, match="three distinct"):
        freeze_plan(tasks=plan["tasks"], seeds=seeds, budget=budget, config=config, artifacts=artifacts)


def test_frozen_config_policy_and_plan_reject_changes(frozen):
    plan, budget, config, artifacts = frozen
    with pytest.raises(ValueError, match="configuration"):
        verify_frozen(plan, budget=budget, config={**config, "version": "later"}, artifacts=artifacts)
    artifacts["trained"].write_bytes(b"different checkpoint")
    with pytest.raises(ValueError, match="artifact"):
        verify_frozen(plan, budget=budget, config=config, artifacts=artifacts)
    plan["tasks"]["large"]["families"]["edges"].append("leaked-case")
    with pytest.raises(ValueError, match="plan changed"):
        summarize(plan, [])


def test_family_balancing_differs_from_pooled_accuracy(deck):
    result = score_record(build_record(deck, passed=["edge-0"]), deck)
    assert result["C_family"] == 0.5
    assert result["score"] == pytest.approx(0.4)
    assert result["S"] == result["B"] == 0


def test_invalid_candidate_stays_zero_and_missing_cases_are_unassessed(deck):
    result = score_record(build_record(deck, policy_eligible=False, cases=[]), deck)
    assert result["score"] == 0
    assert result["families"]["production"] == {"passed": 0, "assessed": 0, "total": 3}
    with pytest.raises(IncompleteEvaluation, match="complete correctness"):
        score_record(build_record(deck, cases=[]), deck)


@pytest.mark.parametrize("change", ["duplicate", "unknown", "nonboolean", "policy", "infrastructure"])
def test_bad_case_evidence_rejected(deck, change):
    record = build_record(deck)
    if change == "duplicate":
        record["cases"].append(deepcopy(record["cases"][0]))
    elif change == "unknown":
        record["cases"][0]["key"] = "unexpected"
    elif change == "nonboolean":
        record["cases"][0]["passed"] = 1
    elif change == "policy":
        record["cases"][0]["policy_violation"] = True
    else:
        record["cases"][0]["infrastructure_error"] = "driver unavailable"
    with pytest.raises(ValueError):
        score_record(record, deck)


def test_speed_uses_raw_latencies_and_excludes_ragged_from_aggregate(deck):
    keys = [key for group in deck["families"].values() for key in group]
    timings = [
        {"id": key, "candidate_seconds": 1.0, "reference_seconds": 2.0} for key in deck["performance"]["timed_cases"]
    ]
    timings[-1]["reference_seconds"] = 0.001
    record = build_record(deck, passed=keys, timing_complete=True, original_reward=1, timings=timings)
    assert score_record(record, deck)["score"] == pytest.approx(1.0)
    record["original_reward"] = 0
    with pytest.raises(ValueError, match="binary reward"):
        score_record(record, deck)
    record["timings"][0]["reference_seconds"] = 0.4
    record["timings"][1]["reference_seconds"] = 4.0
    result = score_record(record, deck)
    assert result["S"] == pytest.approx(0.8)
    assert result["B"] == 0
    assert result["score"] == pytest.approx(0.92)


@pytest.mark.parametrize("bad_latency", [0.0, -1.0, float("inf"), float("nan"), True])
def test_invalid_latencies_never_receive_speed_credit(deck, bad_latency):
    keys = [key for group in deck["families"].values() for key in group]
    record = build_record(
        deck,
        passed=keys,
        timings=[
            {
                "id": "dense-0",
                "candidate_seconds": bad_latency,
                "reference_seconds": 1.0,
            }
        ],
    )
    with pytest.raises(ValueError, match="latencies"):
        score_record(record, deck)


def test_incomplete_timing_and_speed_before_correctness_rejected(deck):
    record = build_record(deck, timing_complete=True)
    with pytest.raises(IncompleteEvaluation, match="timing"):
        score_record(record, deck)
    record["timing_complete"] = False
    record["timings"] = [{"id": "dense-0", "candidate_seconds": 1.0, "reference_seconds": 2.0}]
    with pytest.raises(ValueError, match="eligible correctness"):
        score_record(record, deck)


@pytest.mark.parametrize("change", ["missing", "duplicate", "extra", "infrastructure", "policy", "plan"])
def test_no_episode_can_be_dropped_replaced_or_misidentified(frozen, change):
    plan = frozen[0]
    records = build_results(plan)
    if change == "missing":
        records.pop()
    elif change == "duplicate":
        records.append(deepcopy(records[0]))
    elif change == "extra":
        records[0]["seed"] = 1000
    elif change == "infrastructure":
        records[0]["status"] = "infrastructure_error"
    elif change == "policy":
        records[0]["policy_sha256"] = plan["artifacts"]["trained"]
    else:
        records[0]["plan_fingerprint"] = "another plan"
    with pytest.raises(ValueError):
        summarize(plan, records)


def test_paired_summary_includes_failures_and_weights_tasks_equally(frozen):
    plan = frozen[0]
    records = build_results(plan)
    for row in records:
        if row["task"] == "large" and row["policy"] == "trained":
            for case in row["cases"]:
                case["passed"] = True
        if row["task"] == "small" and row["policy"] == "trained" and row["seed"] == 3:
            row["policy_eligible"] = False
            row["cases"] = []
    summary = summarize(plan, records)
    assert summary["base"] == 0.0
    assert summary["trained"] == pytest.approx(0.4)
    assert summary["episodes"] == 12
    assert summary["tasks"]["small"]["trained"]["episodes"] == 3
    assert summary["tasks"]["small"]["trained"]["policy_eligible_rate"] == pytest.approx(2 / 3)
    assert summary["difference_ci95"] is None  # A degenerate bootstrap is unresolved.


def test_bootstrap_resamples_whole_pairs_reproducibly(frozen):
    plan = frozen[0]
    records = build_results(plan)
    for row in records:
        if row["policy"] == "trained" and row["seed"] != 19:
            row["cases"][0]["passed"] = True
    first = summarize(plan, records)
    second = summarize(plan, list(reversed(records)))
    assert first == second
    assert first["difference"] == pytest.approx(0.8 / 3)
    assert first["difference_ci95"][0] < first["difference"] < first["difference_ci95"][1]
    assert first["bootstrap_seed"] == 73021
    assert first["bootstrap_resamples"] == 10000


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
