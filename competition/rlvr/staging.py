"""Stage the original evaluation tasks for the native Harbor bridge, with exact source hashes."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

TASKS = {"deepselect-topk": "topk", "opencv-contours": "find_contours"}
SOURCE_ROOT = Path(__file__).with_name("task_sources")


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage_tasks(output: Path) -> dict:
    """Create only bridge task packages; hidden cases, references and rewards stay outside them."""
    output = Path(output).resolve()
    repo = Path(__file__).resolve().parents[2]
    if output.is_relative_to(repo):
        raise ValueError("Staged task packages must live outside the repository")
    provenance = json.loads(Path(__file__).with_name("grader_sources.json").read_text())
    originals = {row["destination"]: row["source_sha256"] for row in provenance["files"] if row["destination"]}
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    manifests = {}
    for task_id, entrypoint in TASKS.items():
        source, destination = SOURCE_ROOT / task_id, output / task_id
        (destination / "environment").mkdir(parents=True)
        (destination / "tests").mkdir()
        for name, target in (
            ("instruction.md", "instruction.md"),
            ("environment/starter.py.txt", "starter.py"),
            ("original_task.toml", "original_task.toml"),
        ):
            original = source / name
            if _sha256(original) != originals[str(original.relative_to(repo))]:
                raise ValueError(f"Original task source changed: {original}")
            shutil.copyfile(original, destination / target)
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
            "starter_sha256": _sha256(destination / "starter.py"),
        }
        (destination / "rlvr.json").write_text(json.dumps(manifest, indent=2) + "\n")
        manifests[task_id] = manifest
    report = {
        "schema": 1,
        "source_revision": provenance["source_revision"],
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
    args = parser.parse_args()
    sys.stdout.write(json.dumps(stage_tasks(args.output), indent=2) + "\n")


if __name__ == "__main__":
    main()
