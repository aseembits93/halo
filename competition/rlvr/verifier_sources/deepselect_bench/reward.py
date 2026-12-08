"""Versioned performance objective, evaluated only by the protected supervisor."""

import math

from .cases import performance_cases

REWARD_VERSION = "fp32-dense-speedup-v2"
TIMER = "isolated-request-wall-v1"
MIN_SPEEDUP = 1.10
MIN_FAMILY_SPEEDUP = 1.0
MIN_CASE_SPEEDUP = 0.5


def performance_gate(candidate_cases, baseline_cases):
    expected = {case.id for case in performance_cases()}
    a = {case["id"]: case for case in candidate_cases}
    b = {case["id"]: case for case in baseline_cases}
    if len(a) != len(candidate_cases) or len(b) != len(baseline_cases) or set(a) != expected or set(b) != expected:
        raise ValueError("reward requires exactly the full six-case deck on both sides")
    ratios = {}
    for case in performance_cases():
        for data in (a, b):
            latency = data[case.id]["median_us"]
            if not isinstance(latency, (float, int)) or not math.isfinite(latency) or latency <= 0:
                raise ValueError("invalid latency in performance gate")
        if not case.ragged:
            ratios[case.id] = b[case.id]["median_us"] / a[case.id]["median_us"]

    def mean(values):
        values = list(values)
        return math.exp(sum(math.log(value) for value in values) / len(values))

    aggregate = mean(ratios.values())
    families = {
        family: mean(ratios[c.id] for c in performance_cases(family) if not c.ragged) for family in ("sampler",)
    }
    return {
        "version": REWARD_VERSION,
        "passed": aggregate >= MIN_SPEEDUP
        and min(families.values()) >= MIN_FAMILY_SPEEDUP
        and min(ratios.values()) >= MIN_CASE_SPEEDUP,
        "dense_geomean_speedup": aggregate,
        "family_speedups": families,
        "case_speedups": ratios,
        "thresholds": {
            "dense_geomean": MIN_SPEEDUP,
            "each_family": MIN_FAMILY_SPEEDUP,
            "each_dense_case": MIN_CASE_SPEEDUP,
        },
        "baseline_cases": baseline_cases,
    }
