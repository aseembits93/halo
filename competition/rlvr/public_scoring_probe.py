"""Validate public setup and corrected training prompts without sampling task actions."""

import argparse
import hashlib
import importlib
import json
import os
import sys
import time
from pathlib import Path

from competition.rlvr.curriculum_probe import verify_job
from competition.rlvr.policy_config import (
    IDENTITY_TIMEOUT_SECONDS,
    MODEL,
    REVISION,
    InferenceSettings,
    settings_fingerprint,
)
from competition.rlvr.public_runtime import ROOT, file_digest, provision, run_command, write_json
from competition.rlvr.public_score import score
from competition.rlvr.termination import cleanup_on_termination
from competition.rlvr.training_tasks import stage_training_tasks


def _copy_evidence(path, destination):
    limit = 512 * 1024
    size = path.stat().st_size
    digest = file_digest(path)
    with path.open("rb") as source:
        source.seek(max(0, size - limit))
        content = source.read(limit + 1)
    if len(content) > limit or path.stat().st_size != size or (path.suffix == ".json" and size > limit):
        raise ValueError("Probe evidence changed or JSON exceeded the capture limit")
    destination.write_bytes(content)
    return {
        "original_bytes": size,
        "original_sha256": digest,
        "retained_bytes": len(content),
        "retained_sha256": hashlib.sha256(content).hexdigest(),
        "truncated_prefix_bytes": max(0, size - limit),
    }


def _check_corrected_prompts(settings, identity, output):
    pipeline = importlib.import_module("competition.rlvr.training_pipeline")
    tasks = output / "corrected-tasks"
    stage_training_tasks(tasks, profile="scaffolded-v2")
    report = pipeline.audit_corrected_prompts(tasks, settings.cache_dir)
    if any(report[key] != identity[key] for key in ("tokenizer_sha256", "template_sha256")):
        raise ValueError("Corrected prompt validation differs from production tokenizer identity")
    return report


def verify_handoff(config_path, output):
    """Validate in the actual clean scorer environment and identify the unchanged base policy."""
    if any(name in os.environ for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH", "HF_ENDPOINT")):
        raise ValueError("The public handoff inherited authentication or a transport override")
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        raise ValueError("The scorer handoff must be offline after anonymous downloads")
    # The scorer imports mini-swe-agent, installed only by the preceding explicit provision step.
    scorer = importlib.import_module("competition.rlvr.score_model")
    config = scorer.normalize_config(json.loads(config_path.read_text()))
    if config["adapter"] is not None or config["adapter_sha256"] != {}:
        raise ValueError("This mechanical probe identifies the public base only")
    settings = InferenceSettings(cache_dir=config["cache_dir"])
    controller = scorer.SubprocessPolicy(settings, output / "identity-check")
    identity = controller.identify(time.monotonic() + IDENTITY_TIMEOUT_SECONDS)
    if (
        identity.get("model") != MODEL
        or identity.get("revision") != REVISION
        or identity.get("settings_sha256") != settings_fingerprint(settings)
        or identity.get("adapter") is not None
        or identity.get("adapter_files_sha256") != {}
    ):
        raise ValueError("Public base identity differs from the fixed scoring policy")
    write_json(
        output / "handoff.json",
        {
            "status": "passed",
            "config_sha256": file_digest(config_path),
            "identity": identity,
            "corrected_prompts": _check_corrected_prompts(settings, identity, output),
            "task_actions_sampled": 0,
            "model_score_computed": False,
        },
    )


def run(directory):
    provenance = verify_job(directory)
    output = directory / "public-scoring-probe"
    output.mkdir(mode=0o700)
    runtime = Path(os.environ["HF_HOME"]).parent / "public-scoring-runtime"
    public_target = Path("/tmp/halo-public-scoring-probe-opencv")
    report = {
        "schema": 1,
        "kind": "public_provisioning_and_anonymous_base_handoff",
        "status": "running",
        "provenance": provenance,
        "task_actions_sampled": 0,
        "model_score_computed": False,
    }
    write_json(output / "plan.json", report)
    try:
        record = provision(runtime, public_target)
        write_json(output / "runtime.json", record)

        def verify(executable, command, environment):
            if executable != sys.executable or command[1:4] != ["-m", "competition.rlvr.score_model", "--config"]:
                raise ValueError("Public scoring did not hand off to the unchanged standalone evaluator")
            run_command(
                [
                    executable,
                    "-m",
                    "competition.rlvr.public_scoring_probe",
                    "verify",
                    "--config",
                    command[-1],
                    "--output",
                    str(output),
                ],
                output / "handoff.log",
                environment,
                IDENTITY_TIMEOUT_SECONDS + 30,
            )
            request = Path(command[-1]).parent
            for name in ("download.json", "public-model.json", "score.json"):
                write_json(output / name, json.loads((request / name).read_text()))

        config = score(runtime / "runtime.json", "base", None, output / "unused-score", execute=verify)
        handoff = json.loads((output / "handoff.json").read_text())
        if handoff["status"] != "passed" or Path(config["output_directory"]).exists():
            raise ValueError("Mechanical handoff failed or unexpectedly started model scoring")
        report.update(status="passed", public_base_revision=REVISION)
    except BaseException as error:
        report.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        evidence, errors = {}, []
        try:
            paths = {path.name: path for path in sorted((runtime / "provision").glob("*.log"))}
            paths.update(
                (f"{path.parent.name}-{path.name}", path)
                for path in sorted((runtime / "requests").glob("*/*"))
                if path.is_file() and path.suffix in (".log", ".json")
            )
            if (runtime / "incomplete.json").is_file():
                paths["provision-incomplete.json"] = runtime / "incomplete.json"
            for name, path in paths.items():
                try:
                    evidence[name] = _copy_evidence(path, output / name)
                except Exception as error:
                    errors.append({"file": name, "error": f"{type(error).__name__}: {error}"})
            write_json(output / "evidence.json", {"files": evidence, "errors": errors})
        except Exception as error:
            errors.append({"file": "evidence.json", "error": f"{type(error).__name__}: {error}"})
            raise
        finally:
            if errors:
                report.update(status="failed", evidence_errors=errors)
            write_json(output / "report.json", report)
    if report["status"] != "passed":
        raise RuntimeError("Public probe did not preserve complete validation evidence")
    return report


@cleanup_on_termination()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("run")
    verify = commands.add_parser("verify")
    verify.add_argument("--config", type=Path, required=True)
    verify.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    os.chdir(ROOT)
    if args.mode == "run":
        report = run(Path(os.environ["RLVR_OUTPUT_DIR"]))
        sys.stdout.write(json.dumps(report) + "\n")
    else:
        verify_handoff(args.config, args.output)


if __name__ == "__main__":
    main()
