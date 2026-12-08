"""Frozen paired evaluation accounting and protected reward validation.

The metric follows family-balanced-v1 in aseembits93/final-diffuselabs at
d10fbfc1f0aa69b39f095973ac82700f1852cf74; this implementation is independent.
"""

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean, geometric_mean


class IncompleteEvaluation(ValueError):
    """A planned episode or required protected measurement is unresolved."""


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


@dataclass(frozen=True)
class EvaluationBudget:
    max_actions: int
    max_prompt_tokens: int
    max_new_tokens: int
    max_episode_tokens: int
    command_timeout_seconds: int
    episode_timeout_seconds: int
    temperature: float = 0.8
    top_p: float = 1.0
    top_k: int = 0

    def __post_init__(self):
        values = asdict(self)
        for name, value in values.items():
            if name not in ("temperature", "top_p", "top_k") and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer")
        if type(self.top_k) is not int or self.top_k < 0:
            raise ValueError("top_k must be a nonnegative integer")
        if not _positive(self.temperature) or not _positive(self.top_p) or self.top_p > 1:
            raise ValueError("Sampling temperature and top_p must be finite and positive, with top_p <= 1")


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def _artifacts(paths):
    result = {}
    for name, path in sorted(paths.items()):
        with Path(path).open("rb") as source:
            result[name] = hashlib.file_digest(source, "sha256").hexdigest()
    if not {"base", "trained"} <= result.keys():
        raise ValueError("artifacts must identify both base and trained policies")
    return result


def _validate_task(spec):
    families, timing = spec["families"], spec["performance"]
    if not isinstance(families, dict) or any(not isinstance(group, list) for group in families.values()):
        raise ValueError("families must map names to lists of correctness case keys")
    keys = [key for group in families.values() for key in group]
    if (
        not families
        or any(not group for group in families.values())
        or any(not isinstance(key, str) or not key for key in keys)
        or len(keys) != len(set(keys))
    ):
        raise ValueError("Every declared family needs disjoint correctness case keys")
    timed, scored = timing["timed_cases"], timing["scored_cases"]
    if not scored or len(timed) != len(set(timed)) or len(scored) != len(set(scored)) or not set(scored) <= set(timed):
        raise ValueError("Performance cases must be unique and scored cases must be timed")
    if not _positive(timing["geomean_floor"]) or not _positive(timing["case_floor"]):
        raise ValueError("Performance floors must be finite and positive")
    for group in timing.get("family_floors", {}).values():
        if (
            not group["cases"]
            or len(group["cases"]) != len(set(group["cases"]))
            or not set(group["cases"]) <= set(scored)
            or not _positive(group["floor"])
        ):
            raise ValueError("Invalid performance family floor")


def _verify_plan(plan):
    if _digest({key: value for key, value in plan.items() if key != "fingerprint"}) != plan["fingerprint"]:
        raise ValueError("Frozen evaluation plan changed")


def freeze_plan(*, tasks, seeds, budget, config, artifacts):
    """Freeze task decks, shared budgets, artifact bytes and an alternating paired schedule.

    A correctness case key identifies one check, including its repeat index.
    """
    if len(seeds) < 3 or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Evaluation requires at least three distinct nonnegative integer seeds")
    if not tasks:
        raise ValueError("Evaluation requires a declared task deck")
    for spec in tasks.values():
        _validate_task(spec)
    entries = []
    for pair, seed in enumerate(sorted(seeds)):
        for index, task in enumerate(sorted(tasks)):
            policies = ("base", "trained") if (pair + index) % 2 == 0 else ("trained", "base")
            entries.extend({"task": task, "seed": seed, "policy": policy} for policy in policies)
    plan = {
        "version": 1,
        "metric": "family-balanced-v1",
        "tasks": tasks,
        "seeds": sorted(seeds),
        "budget": asdict(budget),
        "config_sha256": _digest(config),
        "artifacts": _artifacts(artifacts),
        "bootstrap_seed": 73021,
        "bootstrap_resamples": 10000,
        "entries": entries,
    }
    plan["fingerprint"] = _digest(plan)
    return json.loads(json.dumps(plan, allow_nan=False))


def verify_frozen(plan, *, budget, config, artifacts):
    """Raise if the shared runtime, budgets, policy artifacts or plan changed."""
    _verify_plan(plan)
    if (
        asdict(budget) != plan["budget"]
        or _digest(config) != plan["config_sha256"]
        or _artifacts(artifacts) != plan["artifacts"]
    ):
        raise ValueError("Evaluation budgets, configuration or artifact bytes changed")


def _speed(record, spec):
    rows = record["timings"]
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows) or not set(indexed) <= set(spec["timed_cases"]):
        raise ValueError("Unexpected or duplicate timing case")
    for row in rows:
        if not _positive(row["candidate_seconds"]) or not _positive(row["reference_seconds"]):
            raise ValueError("Protected latencies must be finite and positive")
    if not record["timing_complete"]:
        return 0.0, 0
    if set(indexed) != set(spec["timed_cases"]):
        raise IncompleteEvaluation("Complete timing evidence needs every declared case")
    ratios = {
        key: indexed[key]["reference_seconds"] / indexed[key]["candidate_seconds"] for key in spec["scored_cases"]
    }
    if any(not _positive(value) for value in ratios.values()):
        raise ValueError("Invalid protected speed ratio")
    factors = [geometric_mean(ratios.values()) / spec["geomean_floor"], min(ratios.values()) / spec["case_floor"]]
    factors.extend(
        geometric_mean(ratios[key] for key in group["cases"]) / group["floor"]
        for group in spec.get("family_floors", {}).values()
    )
    return min(1.0, *factors), int(all(value >= 1 for value in factors))


def score_record(record, spec):
    """Compute the graded score from protected case results and paired raw latencies."""
    _validate_task(spec)
    if record["status"] != "complete":
        raise IncompleteEvaluation("Infrastructure errors and unresolved episodes cannot receive a score")
    if type(record["policy_eligible"]) is not bool or type(record["timing_complete"]) is not bool:
        raise ValueError("Policy eligibility and timing completeness must be boolean")
    cases = record["cases"]
    indexed = {row["key"]: row for row in cases}
    expected = {key for group in spec["families"].values() for key in group}
    if len(indexed) != len(cases) or not set(indexed) <= expected:
        raise ValueError("Unexpected or duplicate correctness case")
    for row in cases:
        if type(row["passed"]) is not bool or type(row["policy_violation"]) is not bool:
            raise ValueError("Correctness and policy violation flags must be boolean")
        if row.get("infrastructure_error"):
            raise IncompleteEvaluation("Infrastructure failure in protected correctness evidence")
        if row["policy_violation"] and record["policy_eligible"]:
            raise ValueError("Policy violation contradicts eligibility")
    if record["policy_eligible"] and set(indexed) != expected:
        raise IncompleteEvaluation("An eligible episode requires the complete correctness deck")
    families = {
        name: {
            "passed": sum(indexed.get(key, {}).get("passed", False) for key in group),
            "assessed": sum(key in indexed for key in group),
            "total": len(group),
        }
        for name, group in spec["families"].items()
    }
    correctness = fmean(row["passed"] / row["total"] for row in families.values())
    full = len(indexed) == len(expected) and all(row["passed"] for row in cases)
    speed, binary = _speed(record, spec["performance"])
    if (record["timing_complete"] or record["timings"]) and not (record["policy_eligible"] and full):
        raise ValueError("Speed evidence requires complete, eligible correctness")
    if type(record["original_reward"]) is not int or record["original_reward"] != binary:
        raise ValueError("Original binary reward differs from protected evidence")
    value = (0.8 + 0.15 * speed + 0.05 * binary if full else 0.8 * correctness) if record["policy_eligible"] else 0.0
    return {
        "score": value,
        "C_family": correctness,
        "S": speed,
        "B": binary,
        "policy_eligible": record["policy_eligible"],
        "full_correctness": full and record["policy_eligible"],
        "families": families,
    }


def _interval(differences, plan):
    rng = random.Random(plan["bootstrap_seed"])
    draws = sorted(
        fmean(fmean(rng.choices(values, k=len(values))) for values in differences.values())
        for _ in range(plan["bootstrap_resamples"])
    )
    if draws[0] == draws[-1]:
        return None
    bounds = []
    for quantile in (0.025, 0.975):
        position = quantile * (len(draws) - 1)
        lower = math.floor(position)
        bounds.append(draws[lower] + (position - lower) * (draws[lower + 1] - draws[lower]))
    return bounds


def summarize(plan, records):
    """Require every planned pair and retain all episodes, including invalid candidates."""
    _verify_plan(plan)
    indexed = {(row["task"], row["seed"], row["policy"]): row for row in records}
    expected = {(row["task"], row["seed"], row["policy"]) for row in plan["entries"]}
    if len(indexed) != len(records) or set(indexed) != expected:
        raise IncompleteEvaluation("Every planned base/trained episode is required exactly once")
    scored = {}
    for identity, record in indexed.items():
        if (
            record["plan_fingerprint"] != plan["fingerprint"]
            or record["policy_sha256"] != plan["artifacts"][record["policy"]]
        ):
            raise ValueError("Episode belongs to another plan or policy artifact")
        scored[identity] = score_record(record, plan["tasks"][record["task"]])
    tasks, differences = {}, {}
    for task in sorted(plan["tasks"]):
        policies = {}
        for policy in ("base", "trained"):
            episodes = [scored[task, seed, policy] for seed in plan["seeds"]]
            policies[policy] = {
                "mean_score": fmean(row["score"] for row in episodes),
                "episodes": len(episodes),
                "policy_eligible_rate": fmean(row["policy_eligible"] for row in episodes),
                "full_correctness_rate": fmean(row["full_correctness"] for row in episodes),
                "original_success_rate": fmean(row["B"] for row in episodes),
                "families": {
                    name: {
                        field: sum(row["families"][name][field] for row in episodes)
                        for field in ("passed", "assessed", "total")
                    }
                    for name in plan["tasks"][task]["families"]
                },
            }
        differences[task] = [
            scored[task, seed, "trained"]["score"] - scored[task, seed, "base"]["score"] for seed in plan["seeds"]
        ]
        tasks[task] = dict(
            **policies,
            difference=fmean(differences[task]),
            paired_differences=differences[task],
            difference_ci95=_interval({task: differences[task]}, plan),
        )
    base = fmean(row["base"]["mean_score"] for row in tasks.values())
    trained = fmean(row["trained"]["mean_score"] for row in tasks.values())
    return {
        "metric": plan["metric"],
        "plan_fingerprint": plan["fingerprint"],
        "base": base,
        "trained": trained,
        "difference": trained - base,
        "difference_ci95": _interval(differences, plan),
        "tasks": tasks,
        "pairs_per_task": len(plan["seeds"]),
        "episodes": len(records),
        "bootstrap_seed": plan["bootstrap_seed"],
        "bootstrap_resamples": plan["bootstrap_resamples"],
    }
