"""Pure verified reward arithmetic; also copied into the protected supervisor."""

import math

VERSION = "graded-v1"
TOTALS = {"deepselect-topk": 196, "opencv-contours": 1156}


def infrastructure_error(error, *, origin=None):
    if origin not in (None, "candidate", "verifier"):
        raise ValueError("Unknown protected error origin")
    if origin == "candidate":
        return False
    if origin == "verifier":
        return True
    text = str(error).lower()
    return any(
        term in text
        for term in (
            "out of memory",
            "no kernel image",
            "driver version is insufficient",
            "requires linux root",
            "no insecure fallback",
            "requires libseccomp",
            "cannot establish",
            "cudahostregister",
            "cudahostgetdevicepointer",
            "cannot enable cuda mapped",
            "no module named 'flashinfer'",
            "no module named 'cv2'",
            "killed signal terminated program cc1",
            "no space left on device",
            "timed out",
            "timedout",
            "no module named 'torch'",
            "libcudss.so",
            "nvml_success",
            "cudacachingallocator.cpp",
        )
    )


def components(report, task):
    if report.get("status") == "infrastructure_error" or infrastructure_error(
        report.get("error"), origin=report.get("error_origin")
    ):
        raise ValueError("Infrastructure failure cannot receive a training reward")
    correctness = report["correctness"]
    total = TOTALS[task]
    if correctness["total"] != total or not 0 <= correctness["passed"] <= total:
        raise ValueError("Incorrect full-deck denominator")
    policy = report["submission_policy"]["status"]
    c = correctness["passed"] / total
    if policy != "passed":
        if report.get("reward") != 0:
            raise ValueError("Ineligible policy cannot have binary success")
        return {"C": c, "S": 0.0, "B": 0, "R": 0.0, "policy_eligible": False}
    rows = report.get("correctness_cases", [])
    if (
        not correctness.get("complete")
        or len(rows) != total
        or len({(row["id"], row["seed"]) for row in rows}) != total
        or sum(row["passed"] is True for row in rows) != correctness["passed"]
    ):
        raise ValueError("Need the complete per-case ledger; prefix counts are not rewards")
    gate = report.get("performance_gate")
    s = 0.0
    b = 0
    if c == 1 and report.get("timing_complete") and gate is not None:
        key, threshold, count = (
            ("dense_geomean_speedup", 1.1, 5) if task == "deepselect-topk" else ("geomean_speedup", 1.2, 6)
        )
        ratios = gate["case_speedups"]
        if len(ratios) != count:
            raise ValueError("Missing scored performance cases")
        numbers = [gate[key], *ratios.values()]
        factors = [1.0, gate[key] / threshold, min(ratios.values()) / 0.5]
        if task == "deepselect-topk":
            families = gate["family_speedups"]
            if set(families) != {"sampler"}:
                raise ValueError("Missing family floors")
            numbers += list(families.values())
            factors += [value / 1.0 for value in families.values()]
        if any(not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in numbers):
            raise ValueError("Invalid speed measurement")
        s = min(factors)
        b = int(gate["passed"] is True)
        if bool(b) != all(factor >= 1 for factor in factors):
            raise ValueError("Binary gate disagrees with original thresholds")
    if report.get("reward") != b:
        raise ValueError("Original binary reward disagrees with verified evidence")
    r = 0.8 * c if c < 1 else 0.8 + 0.15 * s + 0.05 * b
    return {"C": c, "S": s, "B": b, "R": r, "policy_eligible": True}
