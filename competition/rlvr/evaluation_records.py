"""Translate protected original-task reports into independently scored paired records.

Case names and the comparison score use the attributed verifier_sources catalog;
evaluation.score_record independently recomputes reward from case outcomes and raw timings.
"""

import hashlib
import json
import math
from collections import defaultdict
from copy import deepcopy
from statistics import geometric_mean, median

from competition.rlvr.evaluation import IncompleteEvaluation, score_record
from competition.rlvr.verifier_sources.bench_common.family_rewards import catalog, score
from competition.rlvr.verifier_sources.bench_common.rlvr_rewards import infrastructure_error
from competition.rlvr.verifier_sources.deepselect_bench.cases import performance_cases as topk_performance


def task_spec(task: str) -> dict:
    """Declare every original case twice with seed-independent repeat keys."""
    cases = catalog(task)
    families = defaultdict(list)
    for name, family in cases.items():
        families[family].extend(f"{name}::repeat-{repeat}" for repeat in (0, 1))
    timed = [
        name
        for name, family in cases.items()
        if family == "production_shapes" and not name.endswith(("-random-sparse", "-random-dense"))
    ]
    if task == "deepselect-topk":
        contracts = {case.id: case.to_dict() for case in topk_performance()}
    else:
        contracts = {
            name: {
                "id": name,
                "height": int(name.rsplit("-", 1)[1]),
                "width": int(name.rsplit("-", 1)[1]),
                "pattern": name.rsplit("-", 1)[0],
                "parameter": 0,
                "scored": True,
            }
            for name in timed
        }
    scored = [name for name in timed if not contracts[name].get("ragged", False)]
    performance = {
        "timed_cases": timed,
        "scored_cases": scored,
        "timing_contracts": contracts,
        "geomean_floor": 1.1 if task == "deepselect-topk" else 1.2,
        "case_floor": 0.5,
        "family_floors": {"sampler": {"cases": scored, "floor": 1.0}} if task == "deepselect-topk" else {},
    }
    return {"families": dict(families), "performance": performance}


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _same_number(actual, expected):
    if (
        type(actual) not in (float, int)
        or not math.isfinite(actual)
        or not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-15)
    ):
        raise ValueError("Reported reward or timing summary differs from independent raw evidence")


def _timing_rows(rows, expected, contracts):
    if not isinstance(rows, list):
        raise ValueError("Protected timing rows must be a list")
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows) or not set(indexed) <= set(expected):
        raise ValueError("Unexpected or duplicate protected timing case")
    for row in rows:
        if any(
            type(row.get(key)) is not type(value) or row.get(key) != value
            for key, value in contracts[row["id"]].items()
        ):
            raise ValueError("Timing metadata differs from the original task case contract")
        samples = row.get("samples_us")
        if not isinstance(samples, list) or len(samples) != 30 or any(not _positive(value) for value in samples):
            raise IncompleteEvaluation("Each measured timing needs all 30 finite positive samples")
        for name, value in (
            ("median_us", median(samples)),
            ("min_us", min(samples)),
            ("p95_us", sorted(samples)[math.ceil(0.95 * len(samples)) - 1]),
        ):
            _same_number(row.get(name), value)
    return indexed


def _paired_timings(report, spec):
    expected = spec["timed_cases"]
    candidate = _timing_rows(report.get("cases", []), expected, spec["timing_contracts"])
    gate = report.get("performance_gate")
    if not report["timing_complete"]:
        if gate is not None:
            raise ValueError("An unfinished timing run cannot contain a completed performance gate")
        return []
    if not isinstance(gate, dict):
        raise IncompleteEvaluation("Complete timing requires protected reference measurements")
    reference = _timing_rows(gate.get("baseline_cases"), expected, spec["timing_contracts"])
    if set(candidate) != set(expected) or set(reference) != set(expected):
        raise IncompleteEvaluation("Complete timing requires the full candidate and reference decks")
    protocol = report.get("protocol", {})
    timer = "isolated-request-wall-v1" if report["task"] == "deepselect-topk" else "contours-cpu-roundtrip-v1"
    if any(protocol.get(key) != value for key, value in {"timer": timer, "warmup": 10, "repeats": 30}.items()):
        raise ValueError("Timing protocol differs from the original warmup, repeat count or timer")
    ratios = {name: reference[name]["median_us"] / candidate[name]["median_us"] for name in spec["scored_cases"]}
    if set(gate.get("case_speedups", {})) != set(ratios):
        raise ValueError("Performance gate changed the scored timing deck")
    for name, ratio in ratios.items():
        _same_number(gate["case_speedups"][name], ratio)
    aggregate = geometric_mean(ratios.values())
    if report["task"] == "deepselect-topk":
        _same_number(gate.get("dense_geomean_speedup"), aggregate)
        if set(gate.get("family_speedups", {})) != {"sampler"}:
            raise ValueError("The TopK performance gate must retain the sampler family floor")
        _same_number(gate["family_speedups"]["sampler"], aggregate)
        thresholds = {"dense_geomean": 1.1, "each_family": 1.0, "each_dense_case": 0.5}
    else:
        _same_number(gate.get("geomean_speedup"), aggregate)
        thresholds = {"geomean": 1.2, "each_case": 0.5}
    if (
        gate.get("thresholds") != thresholds
        or any(type(value) not in (float, int) for value in gate.get("thresholds", {}).values())
        or type(gate.get("passed")) is not bool
    ):
        raise ValueError("Performance gate changed the original thresholds or binary flag")
    return [
        {
            "id": name,
            "candidate_seconds": candidate[name]["median_us"] / 1e6,
            "reference_seconds": reference[name]["median_us"] / 1e6,
            "candidate": deepcopy(candidate[name]),
            "reference": deepcopy(reference[name]),
        }
        for name in expected
    ]


def build_record(
    report: dict, *, plan: dict, policy: str, seed: int, source_sha256: str | None, family_score: dict | None = None
) -> dict:
    """Validate protected evidence and bind it to one planned model/seed; never fill missing outcomes.

    source_sha256 is the trusted captured artifact hash, or None for an invalid-artifact sentinel.
    Infrastructure errors and incomplete eligible decks raise IncompleteEvaluation.
    """
    task = report["task"]
    spec = task_spec(task)
    if type(report.get("schema_version")) is not int or report["schema_version"] != 2:
        raise ValueError("Expected protected complete-deck report schema 2")
    if plan["tasks"].get(task) != spec or {"task": task, "seed": seed, "policy": policy} not in plan["entries"]:
        raise ValueError("Report does not belong to the frozen original-task evaluation plan")
    if policy not in ("base", "trained") or type(seed) is not int or seed < 0 or report.get("seed") != seed:
        raise ValueError("Report policy or input seed differs from the planned episode")
    if report.get("status") == "infrastructure_error" or infrastructure_error(
        report.get("error"), origin=report.get("error_origin")
    ):
        raise IncompleteEvaluation("Protected grader encountered an infrastructure failure")
    ledger = report.get("correctness_cases", [])
    if not isinstance(ledger, list):
        raise ValueError("Protected correctness outcomes must be a list")
    if any(infrastructure_error(row.get("error"), origin=row.get("error_origin")) for row in ledger):
        raise IncompleteEvaluation("Protected correctness case encountered an infrastructure failure")
    if type(report.get("timing_complete")) is not bool or type(report.get("reward")) is not int:
        raise ValueError("Timing completeness and original binary reward have invalid types")
    if source_sha256 is None:
        if not (
            report.get("source_is_sentinel") is True
            and report.get("artifact_valid") is False
            and report.get("source_code") == ""
            and not ledger
        ):
            raise ValueError("Missing captured artifacts require the explicit empty-source policy-failure sentinel")
    elif report.get("source_is_sentinel") or report.get("source_sha256") != source_sha256:
        raise ValueError("Protected report source differs from the captured submission")
    eligible = report.get("submission_policy", {}).get("status") == "passed"
    if eligible and (not report["correctness"].get("complete") or len(ledger) != 2 * len(catalog(task))):
        raise IncompleteEvaluation("An eligible episode requires the complete original correctness deck")
    original = score(report, task)
    if family_score is not None and any(family_score.get(key) != value for key, value in original.items()):
        raise ValueError("Stored family score differs from the protected report")
    names = {name: index for index, name in enumerate(catalog(task))}
    cases = []
    for row in ledger:
        offset = row["seed"] - seed - names[row["id"]]
        repeat = (0, 104729).index(offset)
        cases.append({**deepcopy(row), "key": f"{row['id']}::repeat-{repeat}", "repeat_index": repeat})
    record = {
        "task": task,
        "seed": seed,
        "policy": policy,
        "plan_fingerprint": plan["fingerprint"],
        "policy_sha256": plan["artifacts"][policy],
        "status": "complete",
        "policy_eligible": original["policy_eligible"],
        "timing_complete": report["timing_complete"],
        "original_reward": report["reward"],
        "cases": cases,
        "timings": _paired_timings(report, spec["performance"]),
        "correctness_complete": report["correctness"]["complete"],
        "source_sha256": report["source_sha256"],
        "family_score": deepcopy(original),
        "grader_status": report["status"],
        "submission_policy": deepcopy(report["submission_policy"]),
        "error": report.get("error"),
        "unscored_candidate_timings": deepcopy(report.get("cases", [])) if not report["timing_complete"] else [],
        "timing_diagnostics": deepcopy(report.get("diagnostics", [])),
        "canonical_report_sha256": hashlib.sha256(
            json.dumps(report, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    independent = score_record(record, spec)
    for name in ("score", "S", "B"):
        _same_number(independent[name], original[name])
    if original["C_family"] is not None:
        _same_number(independent["C_family"], original["C_family"])
    for name, family in original["families"].items():
        if any(independent["families"][name][key] != family[key] for key in ("passed", "assessed", "total")):
            raise ValueError("Independent family accounting differs from the protected ledger")
    return record
