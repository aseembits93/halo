"""Validate scaffolded contracts using fixed CUDA fixtures and the enabled protected grader."""

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from pathlib import Path

from competition.rlvr.grading import _read_regular
from competition.rlvr.termination import cleanup_on_termination
from competition.rlvr.training_grading import evaluate
from competition.rlvr.training_tasks import CURRICULUM_TASKS, SOURCE_ROOT, score_report, training_manifest
from competition.rlvr.verifier_sources.bench_common import isolation
from competition.rlvr.verifier_sources.bench_common.reporting import write_report

FIXTURE = Path(__file__).with_name("validation_fixtures") / "curriculum_cuda.py.txt"
FIXTURE_HASHES = {
    "correct": "1652e57aff8d549d685e1ec51347c743a34661328fbab324b357f072aa6fe6a3",
    "wrong": "165ffec578ff48cc1d7b7a9fd7031a53513aba4d09e6c92bacca6b1b9ea561d2",
    "mutation": "3167d05d1273b3764d07fbbc280d13062c1bab87f68a53d1960e8f5c9ab07d91",
}
STARTER_HASHES = {
    "train-affine-int": "a12910eb3a9c3ea01ba85e522bd9dff98a240d2d02b2bdf36a6b9a9c34ba459e",
    "train-row-total": "877d49f5c8ca87732e3c0d1e8b29da0877ce3ea34d67b68283b9049d752ef6ca",
}
PROBE_SEEDS = {"train-affine-int": 93001, "train-row-total": 93002}
VARIANTS = ("correct", "untouched", "wrong", "mutation")


def fixture_sources():
    """Return only hash-pinned authored fixtures and the exact public unfinished starters."""
    source = _read_regular(FIXTURE, 262144)
    marker = b"PROBE_MODE = 0\n"
    if hashlib.sha256(source).hexdigest() != FIXTURE_HASHES["correct"] or source.count(marker) != 1:
        raise ValueError("Trusted curriculum fixture hash or mode marker changed")
    variants = {}
    for index, name in enumerate(FIXTURE_HASHES):
        content = source.replace(marker, f"PROBE_MODE = {index}\n".encode(), 1)
        if hashlib.sha256(content).hexdigest() != FIXTURE_HASHES[name]:
            raise ValueError("Trusted curriculum fixture variant changed")
        variants[name] = content
    result = {}
    for task_id in CURRICULUM_TASKS:
        starter = _read_regular(SOURCE_ROOT / task_id / "starter.py.txt", 262144)
        if hashlib.sha256(starter).hexdigest() != STARTER_HASHES[task_id]:
            raise ValueError("Untouched public curriculum starter changed")
        result[task_id] = {**variants, "untouched": starter}
    return result


def verify_job(directory):
    if not directory.is_absolute() or directory != directory.resolve() or not directory.is_dir():
        raise ValueError("Use the existing canonical RLVR_OUTPUT_DIR")
    metadata = directory.stat()
    if metadata.st_uid != os.geteuid() or stat.S_IMODE(metadata.st_mode) != 0o700:
        raise ValueError("Curriculum validation output must be verifier-owned with mode 0700")
    if not isolation.ENDPOINT_READY:
        raise RuntimeError("Curriculum validation requires the enabled protected production endpoint")
    contents = {name: _read_regular(directory / name, 4 * 1024**2) for name in ("launch.json", "runtime-probe.json")}
    launch, runtime = (json.loads(contents[name]) for name in ("launch.json", "runtime-probe.json"))
    if (
        not isinstance(launch.get("reservation_id"), str)
        or not re.fullmatch(r"[0-9a-f]{32}", launch["reservation_id"])
        or not isinstance(launch.get("source_revision"), str)
        or not re.fullmatch(r"[0-9a-f]{40}", launch["source_revision"])
        or runtime.get("uname", {}).get("nodename") != os.uname().nodename
        or runtime.get("preflight_failures") != []
        or (directory / "runtime-probe.json").stat().st_mtime_ns < (directory / "launch.json").stat().st_mtime_ns
    ):
        raise ValueError("Curriculum validation requires successful runtime preflight from this job")
    return {
        "source_revision": launch["source_revision"],
        "reservation_id": launch["reservation_id"],
        "sha256": {name: hashlib.sha256(content).hexdigest() for name, content in contents.items()},
    }


def check_report(report, task_id, variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown fixed curriculum fixture")
    expected_hash = STARTER_HASHES[task_id] if variant == "untouched" else FIXTURE_HASHES[variant]
    if (
        report.get("status") != "complete"
        or report.get("infrastructure_error")
        or report.get("task_id") != task_id
        or report.get("seed") != PROBE_SEEDS[task_id]
        or report.get("source_sha256") != expected_hash
    ):
        raise ValueError("Curriculum fixture lacks a complete correctly bound protected report")
    scored = score_report(report)
    rows = report["cases"]
    if (
        len(rows) != 48
        or not scored["correctness_complete"]
        or any(family["assessed"] != 16 or family["total"] != 16 for family in scored["families"].values())
    ):
        raise ValueError("Every curriculum fixture must complete all 48 checks across three families")
    expected_pass = variant == "correct"
    mutation = variant == "mutation"
    if (
        scored["policy_eligible"] is not (not mutation)
        or scored["reward"] != (0.8 if expected_pass else 0.0)
        or any(
            row["passed"] is not expected_pass
            or row.get("input_unchanged") is not (not mutation)
            or row["policy_violation"] is not mutation
            for row in rows
        )
    ):
        raise ValueError("Curriculum fixture correctness, sentinel, or mutation verdict differs from its contract")
    return scored


def run(directory):
    provenance = verify_job(directory)
    sources = fixture_sources()
    output = directory / "curriculum-probe"
    output.mkdir(mode=0o700, exist_ok=False)
    fixtures = output / "fixed-fixtures"
    fixtures.mkdir(mode=0o700)
    manifest = training_manifest("scaffolded-v1")
    write_report(output / "training-plan.json", manifest)
    report = {
        "schema": 1,
        "kind": "fixed_trusted_curriculum_grader_validation",
        "task_profile": "scaffolded-v1",
        "status": "running",
        "provenance": provenance,
        "training_manifest_sha256": hashlib.sha256((output / "training-plan.json").read_bytes()).hexdigest(),
        "fixture_sha256": FIXTURE_HASHES,
        "starter_sha256": STARTER_HASHES,
        "seeds": PROBE_SEEDS,
        "model_prompts_created": False,
        "training_corpus_created": False,
        "production_endpoint_enabled": isolation.ENDPOINT_READY,
        "results": [],
    }
    write_report(output / "plan.json", report)
    try:
        for task_id in CURRICULUM_TASKS:
            for variant in VARIANTS:
                path = fixtures / f"{task_id}-{variant}.py"
                descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(descriptor, "wb") as destination:
                    destination.write(sources[task_id][variant])
                result_path = output / f"{task_id}-{variant}.json"
                raw = evaluate(task_id, PROBE_SEEDS[task_id], path, result_path)
                saved = _read_regular(result_path, 4 * 1024**2)
                if json.loads(saved) != raw:
                    raise ValueError("Returned curriculum evidence differs from the persisted protected report")
                scored = check_report(raw, task_id, variant)
                report["results"].append(
                    {
                        "task_id": task_id,
                        "variant": variant,
                        "score": scored,
                        "report_sha256": hashlib.sha256(saved).hexdigest(),
                    }
                )
                write_report(output / "progress.json", report)
        report["status"] = "passed"
    except BaseException as error:
        report.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        write_report(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if os.geteuid() != 0:
        raise RuntimeError("Curriculum validation requires the trusted root supervisor")
    os.umask(0o077)
    with cleanup_on_termination():
        report = run(Path(os.environ["RLVR_OUTPUT_DIR"]))
    sys.stdout.write(json.dumps({"status": report["status"], "fixtures_checked": len(report["results"])}) + "\n")


if __name__ == "__main__":
    main()
