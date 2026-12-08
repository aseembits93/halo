"""Serial frozen base-versus-adapter evaluation through separate native Harbor processes."""

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import os
import signal
import stat
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

from competition.rlvr.evaluation import EvaluationBudget, freeze_plan, summarize, verify_frozen
from competition.rlvr.evaluation_records import build_record, task_spec
from competition.rlvr.grading import GRADER_CLEANUP_SECONDS, GRADER_TIMEOUT_SECONDS
from competition.rlvr.mini_agent import MINI_VERSION, ActionSample, EpisodeBudget
from competition.rlvr.policy import SubprocessPolicy, adapter_fingerprints
from competition.rlvr.policy_config import (
    COMMAND_TIMEOUT_SECONDS,
    IDENTITY_TIMEOUT_SECONDS,
    MODEL,
    REVISION,
    InferenceSettings,
    clean_environment,
    settings_fingerprint,
)
from competition.rlvr.reference_runtime import load_reference_runtime
from competition.rlvr.staging import RUNTIME_PROMPT_VERSION, TASKS

WORKSPACE = Path("/tmp/halo-agent-workspace")
ORCHESTRATION_ALLOWANCE_SECONDS = 360
TRIAL_CLEANUP_SECONDS = 45


def _write_json(path, value):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_suffix(path.suffix + ".pending")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as output:
        json.dump(value, output, sort_keys=True, allow_nan=False, indent=2)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def normalize_config(config):
    """Fill only shared episode defaults; require canonical paths and explicit paired seeds."""
    keys = {
        "schema",
        "cache_dir",
        "adapter",
        "tasks_directory",
        "harbor_target",
        "reference_manifest",
        "output_directory",
        "seeds",
        "budget",
    }
    if set(config) != keys or type(config["schema"]) is not int or config["schema"] != 1:
        raise ValueError("Expected the complete paired-evaluation schema 1 configuration")
    seeds = config["seeds"]
    if (
        not isinstance(seeds, list)
        or len(seeds) < 3
        or any(type(seed) is not int or seed < 0 for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("At least three distinct explicit nonnegative integer seeds are required")
    paths = {key: Path(config[key]) for key in keys - {"schema", "seeds", "budget"}}
    if any(not path.is_absolute() or path != path.resolve() for path in paths.values()):
        raise ValueError("Evaluation paths must be absolute and canonical")
    output = paths["output_directory"]
    if output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Evaluation output must be outside the repository")
    for key, path in paths.items():
        exists = path.is_file() if key == "reference_manifest" else path.is_dir()
        if key != "output_directory" and (not exists or output.is_relative_to(path) or path.is_relative_to(output)):
            raise ValueError("Existing inputs and the new output directory must be separate")
        if path.is_relative_to(WORKSPACE) or WORKSPACE.is_relative_to(path):
            raise ValueError("Evaluation inputs and output must be separate from the fixed candidate workspace")
    if not load_reference_runtime(paths["reference_manifest"])["public_pythonpath"]:
        raise ValueError("Original-task evaluation requires the verified public OpenCV and NumPy target")
    budget = EpisodeBudget(**config["budget"])
    return {**config, "budget": asdict(budget), "seeds": sorted(seeds)}


def _policies(config):
    budget = EpisodeBudget(**config["budget"])
    base = InferenceSettings(
        cache_dir=config["cache_dir"], max_prompt_tokens=budget.prompt_tokens, max_new_tokens=budget.action_tokens
    )
    return {"base": base, "trained": replace(base, adapter=config["adapter"])}


def _budget(config, settings):
    episode = EpisodeBudget(**config["budget"])
    return EvaluationBudget(
        episode.actions,
        episode.prompt_tokens,
        episode.action_tokens,
        episode.actions * episode.action_tokens,
        min(COMMAND_TIMEOUT_SECONDS, episode.wall_seconds),
        episode.wall_seconds,
        settings.temperature,
        settings.top_p,
        settings.top_k,
    )


def _tree_files(root):
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Frozen evaluation inputs cannot contain symlinks: {path}")
        if path.is_file():
            result[path.relative_to(root).as_posix()] = path
    return result


def _artifacts(config):
    output, tasks, target = (Path(config[name]) for name in ("output_directory", "tasks_directory", "harbor_target"))
    manifest = json.loads((tasks / "package-manifest.json").read_text())
    reference = load_reference_runtime(config["reference_manifest"])
    if manifest.get("reference_manifest_sha256") != reference["record"]["manifest_sha256"] or any(
        row.get("runtime_adaptation") != RUNTIME_PROMPT_VERSION for row in manifest["tasks"].values()
    ):
        raise ValueError("Staged runtime instructions differ from the frozen reference runtime")
    files = _tree_files(tasks)
    if set(manifest["tasks"]) != set(TASKS) or set(files) != {*manifest["files"], "package-manifest.json"}:
        raise ValueError("Staged evaluation task inventory differs from the original two-task manifest")
    for name, expected in manifest["files"].items():
        with files[name].open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError("A staged task artifact changed")
    artifacts = {policy: output / f"{policy}-identity.json" for policy in ("base", "trained")}
    artifacts["reference-manifest"] = Path(config["reference_manifest"])
    artifacts.update({name: output / name for name in ("config.json", "frozen-config.json", "adapter-hashes.json")})
    artifacts.update({f"task/{name}": path for name, path in files.items()})
    artifacts.update(
        {f"adapter/{name}": Path(config["adapter"]) / name for name in adapter_fingerprints(config["adapter"])}
    )
    source = Path(__file__).resolve().parent
    artifacts.update(
        {
            f"source/{path.relative_to(source).as_posix()}": path
            for path in source.rglob("*")
            if path.is_file() and path.suffix in (".py", ".jinja")
        }
    )
    artifacts.update(
        {
            f"harbor/{path.relative_to(target).as_posix()}": path
            for path in (target / "harbor").rglob("*.py")
            if path.is_file()
        }
    )
    artifacts.update(
        {f"dependency/{path.relative_to(target).as_posix()}": path for path in target.glob("*.dist-info/METADATA")}
    )
    return artifacts


def _runtime_config(config, policies):
    packages = sorted(
        (distribution.metadata["Name"], distribution.version)
        for distribution in importlib.metadata.distributions(path=[config["harbor_target"]])
    )
    if (
        "harbor" not in {name.lower() for name, _ in packages}
        or not (Path(config["harbor_target"]) / "harbor").is_dir()
    ):
        raise ValueError("harbor_target must contain its isolated Harbor installation and package metadata")
    return {
        "configuration": config,
        "policies": {name: asdict(settings) for name, settings in policies.items()},
        "halo_python": sys.executable,
        "workspace": str(WORKSPACE),
        "packages": {
            name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "mini-swe-agent")
        },
        "harbor_packages": packages,
        "reference_runtime": load_reference_runtime(config["reference_manifest"])["record"],
        "grade_timeout_seconds": GRADER_TIMEOUT_SECONDS + GRADER_CLEANUP_SECONDS + 60,
        "orchestration_allowance_seconds": ORCHESTRATION_ALLOWANCE_SECONDS,
        "trial_cleanup_seconds": TRIAL_CLEANUP_SECONDS,
    }


def _verify_pair(identities, policies):
    for name, identity in identities.items():
        if (
            identity.get("model") != MODEL
            or identity.get("revision") != REVISION
            or identity.get("settings_sha256") != settings_fingerprint(policies[name])
        ):
            raise ValueError("A policy identity differs from the pinned model or normalized settings")
        if identity.get("adapter") != policies[name].adapter or identity.get(
            "adapter_files_sha256"
        ) != adapter_fingerprints(policies[name].adapter):
            raise ValueError("A policy identity differs from the selected adapter files")
    differences = {"adapter", "adapter_files_sha256", "settings_sha256"}
    common = [
        {key: value for key, value in identities[name].items() if key not in differences}
        for name in ("base", "trained")
    ]
    if common[0] != common[1]:
        raise ValueError("Base and trained inference differ beyond the trained adapter")


def _stop_trial(process):
    if process.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=TRIAL_CLEANUP_SECONDS)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)


def launch_trial(launch_path, *, config, settings, timeout):
    """Bound one Harbor process; any exception propagates after graceful cleanup to abort the job."""
    home = launch_path.parent / "home"
    home.mkdir(mode=0o700)
    environment = {
        **clean_environment(settings, home),
        "PYTHONPATH": os.pathsep.join((config["harbor_target"], str(Path(__file__).resolve().parents[2]))),
        "RLVR_OUTPUT_DIR": config["output_directory"],
        "RLVR_REFERENCE_MANIFEST": load_reference_runtime(config["reference_manifest"])["RLVR_REFERENCE_MANIFEST"],
    }
    with (launch_path.parent / "harbor.log").open("xb") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "competition.rlvr.harbor_bridge", "--config", str(launch_path)],
            cwd=Path(__file__).resolve().parents[2],
            env=environment,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            code = process.wait(timeout=timeout)
        finally:
            _stop_trial(process)
    if code:
        raise RuntimeError("Native Harbor trial failed; abort the job and inspect its preserved harbor.log")


def _verify_episode(response, entry, identity, episode_budget):
    episode = response["episode"]
    if episode.get("harness") != "mini-swe-agent" or episode.get("mini_version") != MINI_VERSION:
        raise ValueError("Returned episode did not use the pinned real mini-swe-agent harness")
    if (
        episode["policy"] != identity
        or episode["seed"] != entry["seed"]
        or episode["budget"] != asdict(episode_budget)
    ):
        raise ValueError("Returned episode changed the frozen policy, seed or shared budget")
    if episode["task"]["task_id"] != entry["task"] or len(episode["turns"]) > episode_budget.actions:
        raise ValueError("Returned episode changed its task or exceeded its action allowance")
    if not episode["turns"] and episode["exit_status"] not in ("TimeExceeded", "LimitsExceeded"):
        raise ValueError("An empty trajectory needs an explicit exhausted-budget outcome")
    for index, turn in enumerate(episode["turns"]):
        ActionSample(**turn).validate(episode_budget, entry["seed"] + index)
    harbor = response["harbor"]
    if harbor.get("exception_info") is not None or not harbor.get("verifier_result"):
        raise RuntimeError("An incomplete native Harbor result cannot enter paired evaluation")


def _load_trial(directory):
    response = json.loads((directory / "response.json").read_text())
    for key, name in (
        ("harbor", "harbor/trial/result.json"),
        ("episode", "worker/episode/episode.json"),
        ("submission", "worker/captured.json"),
        ("graded_result", "worker/grading/result.json"),
    ):
        if response[key] != json.loads((directory / name).read_text()):
            raise ValueError("Native Harbor response differs from its saved protected artifacts")
    family = json.loads((directory / "worker/grading/family-score.json").read_text())
    if (
        family["protected_report_sha256"]
        != hashlib.sha256((directory / "worker/grading/result.json").read_bytes()).hexdigest()
    ):
        raise ValueError("Protected grading report changed after its family score was recorded")
    capture = response["submission"]
    if capture["status"] == "eligible":
        snapshot = directory / "worker/submission.py"
        if capture["path"] != str(snapshot) or hashlib.sha256(snapshot.read_bytes()).hexdigest() != capture["sha256"]:
            raise ValueError("Saved submission differs from the captured artifact")
    elif capture["status"] != "policy_failure":
        raise ValueError("The captured artifact has no resolved policy outcome")
    return response, family


def run_evaluation(configuration):
    """Persist every planned trial serially; publish a summary only after complete frozen verification."""
    config = normalize_config(configuration)
    output = Path(config["output_directory"])
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    records, active = [], None
    try:
        _write_json(output / "config.json", config)
        policies = _policies(config)
        controllers = {
            name: SubprocessPolicy(settings, output / "identity-checks" / name) for name, settings in policies.items()
        }
        identities = {
            name: controller.identify(time.monotonic() + IDENTITY_TIMEOUT_SECONDS)
            for name, controller in controllers.items()
        }
        _verify_pair(identities, policies)
        for name, identity in identities.items():
            _write_json(output / f"{name}-identity.json", identity)
        _write_json(
            output / "adapter-hashes.json",
            {name: identity["adapter_files_sha256"] for name, identity in identities.items()},
        )
        runtime = _runtime_config(config, policies)
        _write_json(output / "frozen-config.json", runtime)
        budget = _budget(config, policies["base"])
        plan = freeze_plan(
            tasks={task: task_spec(task) for task in TASKS},
            seeds=config["seeds"],
            budget=budget,
            config=runtime,
            artifacts=_artifacts(config),
        )
        _write_json(output / "plan.json", plan)

        def verify():
            live = normalize_config(json.loads((output / "config.json").read_text()))
            if live != config or json.loads((output / "plan.json").read_text()) != plan:
                raise ValueError("Frozen evaluation configuration or plan changed")
            verify_frozen(
                plan, budget=budget, config=_runtime_config(live, _policies(live)), artifacts=_artifacts(live)
            )
            for name, controller in controllers.items():
                if controller.identify(time.monotonic() + IDENTITY_TIMEOUT_SECONDS) != identities[name]:
                    raise ValueError("Frozen policy identity changed during evaluation")

        for index, entry in enumerate(plan["entries"]):
            active = {"ordinal": index, **entry}
            verify()
            if WORKSPACE.exists() or WORKSPACE.is_symlink():
                raise RuntimeError("Candidate workspace remains occupied; abort the job without another trial")
            directory = output / f"trial-{index:04d}"
            directory.mkdir(mode=0o700)
            request = {
                "schema": 1,
                "operation": "episode",
                "task_id": entry["task"],
                "task_directory": str(Path(config["tasks_directory"]) / entry["task"]),
                "output_directory": str(directory / "worker"),
                "workspace": str(WORKSPACE),
                "budget": config["budget"],
                "seed": entry["seed"],
                "policy": asdict(policies[entry["policy"]]),
            }
            _write_json(directory / "request.json", request)
            launch = {
                "request": str(directory / "request.json"),
                "output": str(directory / "response.json"),
                "halo_python": sys.executable,
                "trials_dir": str(directory / "harbor"),
                "trial_name": "trial",
                "grade_timeout_seconds": runtime["grade_timeout_seconds"],
            }
            _write_json(directory / "launch.json", launch)
            launch_trial(
                directory / "launch.json",
                config=config,
                settings=policies[entry["policy"]],
                timeout=budget.episode_timeout_seconds
                + runtime["grade_timeout_seconds"]
                + ORCHESTRATION_ALLOWANCE_SECONDS,
            )
            response, family = _load_trial(directory)
            _verify_episode(response, entry, identities[entry["policy"]], EpisodeBudget(**config["budget"]))
            capture = response["submission"]
            record = build_record(
                response["graded_result"],
                plan=plan,
                policy=entry["policy"],
                seed=entry["seed"],
                source_sha256=capture.get("sha256") if capture["status"] == "eligible" else None,
                family_score=family,
            )
            if response["harbor"]["verifier_result"]["rewards"] != {"reward": record["family_score"]["score"]}:
                raise ValueError("Native Harbor reward differs from independently verified protected evidence")
            verify()
            if WORKSPACE.exists() or WORKSPACE.is_symlink():
                raise RuntimeError("Candidate workspace was not removed; abort the job")
            record["artifacts"] = {
                "trial_directory": str(directory.relative_to(output)),
                **{
                    name: str((directory / relative).relative_to(output))
                    for name, relative in {
                        "harbor": "harbor/trial",
                        "response": "response.json",
                        "episode": "worker/episode",
                        "policy_samples": "worker/policy",
                        "protected_grading": "worker/grading",
                    }.items()
                },
            }
            _write_json(directory / "record.json", record)
            records.append(record)
        verify()
        summary = summarize(plan, records)
        summary["artifacts"] = {
            "plan": "plan.json",
            "config": "frozen-config.json",
            "identities": {name: f"{name}-identity.json" for name in policies},
            "adapter_hashes": "adapter-hashes.json",
            "records": [f"trial-{index:04d}/record.json" for index in range(len(records))],
        }
        _write_json(output / "summary.json", summary)
        return summary
    except BaseException as error:
        _write_json(
            output / "incomplete.json",
            {
                "status": "incomplete",
                "active": active,
                "completed_episodes": len(records),
                "exception_type": type(error).__name__,
                "error": str(error),
                "action": "abort_job_no_retry",
            },
        )
        raise


def _terminate(number, frame):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise SystemExit(128 + number)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    info = args.config.stat()
    if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & 0o077:
        raise ValueError("The evaluation config must be owner-only; use chmod 600 before launch")
    signal.signal(signal.SIGTERM, _terminate)
    run_evaluation(json.loads(args.config.read_text()))


if __name__ == "__main__":
    main()
