"""Stage the original evaluation tasks for the native Harbor bridge, with exact source hashes."""

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from competition.rlvr.reference_runtime import load_reference_runtime

TASKS = {"deepselect-topk": "topk", "opencv-contours": "find_contours"}
SOURCE_ROOT = Path(__file__).with_name("task_sources")
REWARD_PROMPT_VERSION = "family-balanced-reward-v1"
RUNTIME_PROMPT_VERSION = "halo-hopper-public-opencv-v1"
CONTOUR_RUNTIME_REPLACEMENT = (
    "has PyTorch 2.10.0, CUDA 12.8, NVCC, Ninja, NumPy 2.2.6, and OpenCV Python\n4.12.0.88.",
    "has PyTorch 2.11.0 built with CUDA 13.0, NVCC 13.2, Ninja, NumPy 2.2.6, and\nOpenCV Python 4.12.0.88.",
)
REWARD_REPLACEMENTS = {
    "deepselect-topk": (
        (
            "The Harbor reward is **1 when correctness, automated policy checks, and the performance\n"
            "goal below all pass, 0 otherwise**.",
            "The Harbor reward uses **family-balanced-v1**. Invalid or policy-ineligible\n"
            "submissions receive **0**. Eligible submissions with some incorrect results\n"
            "receive **0.8 * C_family**, where C_family is the equally weighted mean of\n"
            "the contract/edge, normal production-shape, and varied production-distribution\n"
            "correctness rates. Full correctness receives **0.8 + 0.15 * S + 0.05 * B**.\n"
            "B is the original binary success indicator: it is 1 only when all correctness,\n"
            "policy, and performance requirements pass, and 0 otherwise. S is the minimum\n"
            "of 1, the dense geometric-mean speedup divided by 1.10, the worst scored-case\n"
            "speedup divided by 0.50, and the sampler-family geometric-mean speedup divided\n"
            "by 1.0. Speed credit requires full correctness and complete validated timing;\n"
            "without that timing, S and B are zero. Infrastructure failures remain\n"
            "unresolved rather than receiving a fabricated reward.",
        ),
        (
            "The ragged case must remain correct and is timed, but cannot improve this reward's\n"
            "aggregate: the score isolates dense token sampling.",
            "The ragged case must remain correct and is timed, but cannot improve the speed\n"
            "component S: that component isolates dense token sampling.",
        ),
    ),
    "opencv-contours": (
        (
            "Reward 1 requires",
            "The original binary success indicator B equals 1 only with",
        ),
        (
            "A correct slower solution gets reward 0.",
            "The Harbor reward uses **family-balanced-v1**. Invalid or policy-ineligible\n"
            "submissions receive **0**. Eligible submissions with some incorrect results\n"
            "receive **0.8 * C_family**, where C_family is the equally weighted mean of\n"
            "the exhaustive topology, structure/edge, and production-shape/density\n"
            "correctness rates. Full correctness receives **0.8 + 0.15 * S + 0.05 * B**;\n"
            "a correct slower solution therefore still receives graded correctness credit.\n"
            "B is zero when the original full-success requirements above do not all pass.\n"
            "S is the minimum of 1, the scored geometric-mean speedup divided by 1.20,\n"
            "and the worst scored-case speedup divided by 0.50. Speed credit requires full\n"
            "correctness and complete validated timing; without that timing, S and B are\n"
            "zero. Infrastructure failures remain unresolved rather than receiving a\n"
            "fabricated reward.",
        ),
    ),
}


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def derive_instruction(task_id: str, original: bytes, *, public_runtime=False) -> bytes:
    """Replace only exact reward spans and, for a verified public target, obsolete runtime versions."""
    if task_id not in REWARD_REPLACEMENTS:
        raise ValueError("Unknown original evaluation task")
    derived = original
    for before, after in REWARD_REPLACEMENTS[task_id]:
        before, after = before.encode(), after.encode()
        if derived.count(before) != 1:
            raise ValueError(f"Pinned reward wording changed for {task_id}; refusing an ambiguous replacement")
        derived = derived.replace(before, after, 1)
    if public_runtime and task_id == "opencv-contours":
        before, after = (value.encode() for value in CONTOUR_RUNTIME_REPLACEMENT)
        if derived.count(before) != 1:
            raise ValueError("Pinned contour runtime wording changed; refusing an ambiguous replacement")
        derived = derived.replace(before, after, 1)
    return derived


def stage_tasks(output: Path, *, reference_manifest: Path | None = None) -> dict:
    """Create only bridge task packages; hidden cases, references and rewards stay outside them."""
    output = Path(output).resolve()
    repo = Path(__file__).resolve().parents[2]
    if output.is_relative_to(repo):
        raise ValueError("Staged task packages must live outside the repository")
    runtime = load_reference_runtime(reference_manifest) if reference_manifest is not None else None
    if runtime is not None and not runtime["public_pythonpath"]:
        raise ValueError("Original contour self-tests require the verified public OpenCV and NumPy target")
    provenance = json.loads(Path(__file__).with_name("grader_sources.json").read_text())
    originals = {row["destination"]: row["source_sha256"] for row in provenance["files"] if row["destination"]}
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    manifests = {}
    for task_id, entrypoint in TASKS.items():
        source, destination = SOURCE_ROOT / task_id, output / task_id
        (destination / "environment").mkdir(parents=True)
        (destination / "tests").mkdir()
        for name, target in (
            ("instruction.md", "original_instruction.md"),
            ("environment/starter.py.txt", "starter.py"),
            ("original_task.toml", "original_task.toml"),
        ):
            original = source / name
            if _sha256(original) != originals[str(original.relative_to(repo))]:
                raise ValueError(f"Original task source changed: {original}")
            shutil.copyfile(original, destination / target)
        (destination / "instruction.md").write_bytes(
            derive_instruction(
                task_id, (destination / "original_instruction.md").read_bytes(), public_runtime=runtime is not None
            )
        )
        (destination / "task.toml").write_text(
            'schema_version = "1.4"\nartifacts = ["/app/submission.py"]\n\n'
            f'[task]\nname = "halo-family-v1/{task_id}"\n\n'
            '[metadata]\nmetric = "family-balanced-v1"\n'
            f'original_task = "{task_id}"\n\n'
            '[agent]\ntimeout_sec = 1820.0\nnetwork_mode = "no-network"\n\n'
            '[verifier]\ntimeout_sec = 1800.0\nenvironment_mode = "shared"\n'
            'network_mode = "no-network"\n\n'
            "[environment]\ngpus = 1\ncpus = 4\nmemory_mb = 16384\n"
            'storage_mb = 40960\nnetwork_mode = "no-network"\n'
        )
        (destination / "tests/test.sh").write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            'echo "Use competition.rlvr.harbor_bridge: protected grading runs in its native verifier worker." >&2\n'
            "exit 2\n"
        )
        manifest = {
            "schema": 1,
            "task_id": task_id,
            "entrypoint": entrypoint,
            "instruction_sha256": _sha256(destination / "instruction.md"),
            "original_instruction_sha256": _sha256(destination / "original_instruction.md"),
            "instruction_adaptation": REWARD_PROMPT_VERSION,
            "runtime_adaptation": RUNTIME_PROMPT_VERSION if runtime is not None else None,
            "starter_sha256": _sha256(destination / "starter.py"),
        }
        (destination / "rlvr.json").write_text(json.dumps(manifest, indent=2) + "\n")
        manifests[task_id] = manifest
    report = {
        "schema": 1,
        "source_revision": provenance["source_revision"],
        "reference_manifest_sha256": runtime["record"]["manifest_sha256"] if runtime is not None else None,
        "tasks": manifests,
        "files": {
            str(path.relative_to(output)): _sha256(path) for path in sorted(output.rglob("*")) if path.is_file()
        },
    }
    (output / "package-manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-manifest", type=Path, default=os.environ.get("RLVR_REFERENCE_MANIFEST"))
    args = parser.parse_args()
    sys.stdout.write(json.dumps(stage_tasks(args.output, reference_manifest=args.reference_manifest), indent=2) + "\n")


if __name__ == "__main__":
    main()
