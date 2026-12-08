"""Versioned CPU-to-CPU latency objective for exact external contours."""

import math
import statistics

from .cases import PERFORMANCE_CASES

TIMER = "contours-cpu-roundtrip-v1"
REWARD_VERSION = "contours-external-none-geomean-1.20-v3"
MIN_SPEEDUP = 1.20
MIN_CASE_SPEEDUP = 0.50


def performance_gate(candidate, baseline):
    expected = {c.id: c.to_dict() for c in PERFORMANCE_CASES}
    rows = []
    for cases in (candidate, baseline):
        indexed = {c["id"]: c for c in cases}
        if len(indexed) != len(cases) or set(indexed) != set(expected):
            raise ValueError("reward requires the complete scored deck")
        for name, row in indexed.items():
            if any(row.get(k) != v for k, v in expected[name].items()):
                raise ValueError("case metadata differs from the versioned deck")
            if not math.isfinite(row["median_us"]) or row["median_us"] <= 0:
                raise ValueError("invalid latency")
        rows.append(indexed)
    a, b = rows
    ratios = {name: b[name]["median_us"] / a[name]["median_us"] for name in expected}
    aggregate = statistics.geometric_mean(ratios.values())
    return {
        "version": REWARD_VERSION,
        "passed": aggregate >= MIN_SPEEDUP and min(ratios.values()) >= MIN_CASE_SPEEDUP,
        "geomean_speedup": aggregate,
        "case_speedups": ratios,
        "thresholds": {"geomean": MIN_SPEEDUP, "each_case": MIN_CASE_SPEEDUP},
        "baseline_cases": baseline,
    }
