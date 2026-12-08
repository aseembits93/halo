"""Family-balanced evaluation of protected complete-deck reports.

This is an evaluation score. It does not change the active RL training reward or
the original binary benchmark success criterion.
"""

import argparse
import hashlib
import json
import logging
from collections import Counter
from pathlib import Path

from .reporting import write_report as write_json
from .rlvr_rewards import components, infrastructure_error

VERSION = "family-balanced-v1"


def catalog(task):
    """Versioned case-family assignment, matching the original full task decks."""
    result = {}
    if task == "deepselect-topk":
        production = (
            "sample-rollout",
            "sample-decode",
            "sample-batch",
            "sample-logits-16",
            "sample-logits-64",
            "sample-ragged",
        )
        for distribution in ("normal", "ties", "constant", "ascending", "extremes"):
            for k in (1, 16, 32, 512, 1024, 4096):
                result[f"stress-sampler-{distribution}-{k}"] = "contract_edges"
        for name in ("stress-sampler-ordered", "stress-sampler-dense-ties"):
            result[name] = "contract_edges"
        for name in production:
            result[name] = "production_shapes"
        for name in production:
            for distribution in (
                "uniform",
                "laplace",
                "exponential",
                "lognormal",
                "shifted-positive",
                "shifted-negative",
                "narrow",
                "wide",
                "constant",
                "ties",
            ):
                result[f"{name}@{distribution}"] = "production_distributions"
    elif task == "opencv-contours":
        for bits in range(512):
            result[f"exhaustive-3x3-{bits}"] = "micro_topologies"
        for h, w in ((1, 1), (1, 33), (35, 1), (17, 19), (65, 127)):
            for pattern in ("empty", "full", "diagonal", "checker", "snake", "nested", "random"):
                result[f"{pattern}-{h}x{w}"] = "structure_and_edges"
        for name in (
            "curves-small",
            "curves-odd",
            "siblings-small",
            "deep-small",
            "label-wrap",
            "holes-small",
            "thin-neck",
            "comb-small",
            "curvature-zigzag",
            "empty-512",
            "full-512",
            "tiny-components",
            "long-snake",
        ):
            result[name] = "structure_and_edges"
        production = ("blobs-512", "blobs-1536", "components-1024", "components-2048", "nested-1024", "paths-1024")
        for name in production:
            result[name] = "production_shapes"
        for name in production:
            for suffix in ("-random-sparse", "-random-dense"):
                result[name + suffix] = "production_shapes"
    else:
        raise ValueError(f"Unknown task: {task}")
    return result


def score(report, task):
    if (
        report.get("grading_protocol") != "full-deck-v1"
        or report.get("reward_version") != "graded-v1"
        or report.get("profile") != "full"
        or report.get("task") != task
    ):
        raise ValueError("Need a protected full-deck graded-v1 report for this task")
    source = report.get("source_code")
    if not isinstance(source, str) or hashlib.sha256(source.encode()).hexdigest() != report.get("source_sha256"):
        raise ValueError("Submission source hash mismatch")
    if report.get("status") not in ("passed", "failed"):
        raise ValueError("Unresolved or infrastructure-failed trial cannot receive a score")
    if report.get("submission_policy", {}).get("status") not in ("passed", "failed", "not_established"):
        raise ValueError("Unresolved policy status")
    if type(report.get("seed")) is not int:
        raise ValueError("Missing grader input seed")
    correctness = report["correctness"]
    if type(correctness.get("complete")) is not bool or any(
        type(correctness.get(key)) is not int for key in ("passed", "total", "attempted")
    ):
        raise ValueError("Invalid correctness summary")
    raw = components(report, task)
    if report.get("reward_components") != raw or report.get("rlvr_reward") != raw["R"]:
        raise ValueError("Training reward report failed independent verification")
    cases = catalog(task)
    totals = Counter(cases.values())
    family_rows = {
        family: {"weight": 1 / 3, "passed": 0, "assessed": 0, "total": 2 * total, "rate": None}
        for family, total in totals.items()
    }
    ledger = report.get("correctness_cases", [])
    if not isinstance(ledger, list) or correctness["attempted"] != len(ledger):
        raise ValueError("Case ledger and attempted total disagree")
    expected = {(name, report["seed"] + offset + index) for index, name in enumerate(cases) for offset in (0, 104729)}
    seen = set()
    counts = Counter()
    for row in ledger:
        identity = (row["id"], row["seed"])
        if (
            type(row["seed"]) is not int
            or identity not in expected
            or identity in seen
            or type(row["passed"]) is not bool
            or type(row.get("policy_violation")) is not bool
        ):
            raise ValueError("Unexpected, duplicated, or invalid case ledger entry")
        if infrastructure_error(row.get("error"), origin=row.get("error_origin")):
            raise ValueError("Infrastructure failure in case ledger cannot receive a score")
        if row["policy_violation"] and raw["policy_eligible"]:
            raise ValueError("Case policy violation contradicts policy eligibility")
        seen.add(identity)
        counts[row["id"]] += 1
        family = family_rows[cases[row["id"]]]
        family["assessed"] += 1
        family["passed"] += int(row["passed"])
    if sum(row["passed"] for row in family_rows.values()) != correctness["passed"]:
        raise ValueError("Case ledger and correctness total disagree")
    complete = correctness["complete"]
    if complete:
        if counts != Counter(dict.fromkeys(cases, 2)):
            raise ValueError("Evaluation requires two checks for every declared case")
        for family in family_rows.values():
            family["rate"] = family["passed"] / family["total"]
        balanced = sum(row["rate"] for row in family_rows.values()) / 3
    else:
        balanced = None
        if raw["policy_eligible"]:
            raise ValueError("Incomplete eligible trial cannot receive a score")
    if not raw["policy_eligible"]:
        value = 0.0
    elif report["correctness"]["passed"] == report["correctness"]["total"]:
        value = 0.8 + 0.15 * raw["S"] + 0.05 * raw["B"]
    else:
        value = 0.8 * balanced
    return {
        "version": VERSION,
        "task": task,
        "score": value,
        "correctness_complete": complete,
        "C_family": balanced,
        "C_raw": raw["C"] if complete else None,
        "S": raw["S"],
        "B": raw["B"],
        "policy_eligible": raw["policy_eligible"],
        "families": family_rows,
        "training_reward": raw["R"],
        "source_sha256": report["source_sha256"],
        "input_seed": report["seed"],
        "protocol": report.get("protocol"),
        "isolation": report.get("isolation"),
        "hardware": report.get("hardware"),
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True)
    parser.add_argument("--task", choices=["deepselect-topk", "opencv-contours"], required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise ValueError("Use a new output path; preserve previous evaluation artifacts")
    report_bytes = Path(args.report).read_bytes()
    result = score(json.loads(report_bytes), args.task)
    result["protected_report_sha256"] = hashlib.sha256(report_bytes).hexdigest()
    write_json(output, result)
    logging.info(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
