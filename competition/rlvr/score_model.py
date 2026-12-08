"""Score one pinned policy offline using already provisioned native Harbor and reference runtimes."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import signal
import stat
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from competition.rlvr.evaluation import IncompleteEvaluation, score_record
from competition.rlvr.evaluation_records import build_record, task_spec
from competition.rlvr.filesystem_boundary import require_private_roots
from competition.rlvr.grading import _read_regular
from competition.rlvr.mini_agent import MINI_VERSION, EpisodeBudget
from competition.rlvr.model_cache import pinned_snapshot
from competition.rlvr.paired_evaluation import (
    ORCHESTRATION_ALLOWANCE_SECONDS,
    WORKSPACE,
    _artifacts,
    _budget,
    _load_trial,
    _runtime_config,
    _verify_episode,
    _write_json,
    launch_trial,
)
from competition.rlvr.policy import SubprocessPolicy, adapter_fingerprints
from competition.rlvr.policy_config import (
    IDENTITY_TIMEOUT_SECONDS,
    MODEL,
    REVISION,
    InferenceSettings,
    settings_fingerprint,
)
from competition.rlvr.reference_runtime import load_reference_runtime, preflight
from competition.rlvr.runtime_probe import build_report
from competition.rlvr.staging import stage_tasks
from competition.rlvr.termination import cleanup_on_termination

ROOT = Path(__file__).resolve().parents[2]
PLAN_PATH = Path(__file__).with_name("eval_plan.json")
REQUIREMENTS_PATH = Path(__file__).with_name("harbor-requirements.txt")


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def _file_digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def normalize_config(config):
    """Accept paths and a hash-bound local adapter, never alternate decks, seeds, or generation settings."""
    keys = {
        "schema",
        "cache_dir",
        "adapter",
        "adapter_sha256",
        "harbor_target",
        "reference_manifest",
        "output_directory",
    }
    if (
        not isinstance(config, dict)
        or set(config) != keys
        or type(config["schema"]) is not int
        or config["schema"] != 1
    ):
        raise ValueError("Expected the complete standalone scoring schema 1 configuration")
    if os.geteuid() != 0 or sys.platform != "linux":
        raise RuntimeError("Protected scoring requires the root Linux Halo runtime")
    paths = {}
    for name in keys - {"schema", "adapter_sha256"}:
        if name == "adapter" and config[name] is None:
            continue
        value = config[name]
        if not isinstance(value, str) or not value:
            raise ValueError("Scoring paths must be explicit strings")
        path = Path(value)
        if not path.is_absolute() or path != path.resolve():
            raise ValueError("Scoring paths must be canonical absolute paths")
        paths[name] = path
    output = paths["output_directory"]
    if output.exists() or output.is_symlink() or output.is_relative_to(ROOT) or not output.parent.is_dir():
        raise ValueError("Scoring requires a fresh external output directory with an existing private parent")
    protected = [ROOT, output.parent]
    for name, path in paths.items():
        if path.is_relative_to(WORKSPACE) or WORKSPACE.is_relative_to(path):
            raise ValueError("Scoring paths must be separate from the fixed candidate workspace")
        if name == "output_directory":
            continue
        exists = path.is_file() if name == "reference_manifest" else path.is_dir()
        if not exists or output.is_relative_to(path) or path.is_relative_to(output):
            raise ValueError("Existing scoring inputs and fresh output must be separate")
        protected.append(path.parent if name == "reference_manifest" else path)
    require_private_roots(protected, WORKSPACE)
    for name in ("adapter_config.json", "adapter_model.safetensors") if config["adapter"] else ():
        path = paths["adapter"] / name
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != 0 or info.st_mode & 0o022:
            raise ValueError("The adapter must contain protected regular PEFT files")
    if adapter_fingerprints(config["adapter"]) != config["adapter_sha256"]:
        raise ValueError("Selected adapter bytes differ from their declared SHA-256 hashes")
    if not load_reference_runtime(config["reference_manifest"])["public_pythonpath"]:
        raise ValueError("Original task self-tests require the verified public OpenCV and NumPy target")
    return json.loads(json.dumps(config, allow_nan=False))


def verify_dependencies(target):
    """Validate the existing isolated Harbor closure without importing it into the policy interpreter."""
    expected = {}
    for line in REQUIREMENTS_PATH.read_text().splitlines():
        if line.startswith("harbor @ "):
            name, version = "harbor", "0.27.0"
        else:
            name, version = line.split("==")
        expected[name.lower().replace("_", "-")] = version
    distributions = list(importlib.metadata.distributions(path=[target]))
    actual = {dist.metadata["Name"].lower().replace("_", "-"): dist.version for dist in distributions}
    if actual != expected or len(distributions) != len(actual) or not (Path(target) / "harbor").is_dir():
        raise ValueError("Existing Harbor target must match the complete pinned requirements exactly")
    if importlib.metadata.version("mini-swe-agent") != MINI_VERSION:
        raise ValueError("The existing policy runtime needs the pinned real mini-swe-agent package")


@contextmanager
def overall_deadline(seconds):
    """Interrupt the active supervisor and let its existing finally blocks finish cleanup."""
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise RuntimeError("Standalone scoring cannot replace an existing process deadline")

    def expired(number, frame):
        signal.signal(signal.SIGALRM, signal.SIG_IGN)
        raise TimeoutError("Standalone scoring exhausted its fixed overall deadline")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _fixed_plan():
    plan = json.loads(PLAN_PATH.read_text())
    for name, field in (
        ("training_plan.json", "training_plan_sha256"),
        ("harbor-requirements.txt", "harbor_requirements_sha256"),
        ("grader_sources.json", "grader_sources_sha256"),
    ):
        if _file_digest(PLAN_PATH.with_name(name)) != plan[field]:
            raise ValueError("The committed evaluation dependency or training plan binding changed")
    return plan


def _artifact_hashes(config, policy):
    # Reuse the paired evaluator's exact task/runtime/source/adapter artifact checks.
    paths = _artifacts(config)
    del paths["trained" if policy == "base" else "base"]
    paths["eval-plan"] = PLAN_PATH
    paths["harbor-requirements"] = REQUIREMENTS_PATH
    paths["reference-evidence"] = Path(config["output_directory"]) / "reference-evidence.json"
    paths["runtime-probe"] = Path(config["output_directory"]) / "runtime-probe.json"
    for name in ("training_plan.json", "grader_sources.json"):
        paths[name] = PLAN_PATH.with_name(name)
    paths.update(
        {
            f"reference-preflight/{path.name}": path
            for path in (Path(config["output_directory"]) / "reference-preflight").glob("*.json")
        }
    )
    return {name: _file_digest(path) for name, path in paths.items()}


def summarize_model(plan, records):
    """Require every selected-policy episode before reporting equally weighted task means."""
    entries = [{key: record[key] for key in ("task", "seed", "policy")} for record in records]
    if entries != plan["entries"] or not entries:
        raise IncompleteEvaluation("A standalone score requires every frozen task and seed, exactly once")
    scores = {task: [] for task in plan["tasks"]}
    for record in records:
        if (
            record["plan_fingerprint"] != plan["fingerprint"]
            or record["policy_sha256"] != plan["artifacts"][record["policy"]]
        ):
            raise ValueError("A protected record belongs to a different frozen scoring plan or model")
        scores[record["task"]].append(score_record(record, plan["tasks"][record["task"]])["score"])
    task_means = {task: fmean(values) for task, values in scores.items()}
    return {
        "schema": 1,
        "status": "complete",
        "mode": "single-model",
        "metric": plan["metric"],
        "policy": entries[0]["policy"],
        "episodes": len(records),
        "seeds": plan["seeds"],
        "task_means": task_means,
        "score": fmean(task_means.values()),
        "plan_fingerprint": plan["fingerprint"],
    }


def run_scoring(configuration):
    """Run full trusted preflight and six serial native Harbor episodes; never retry an unresolved trial."""
    config = normalize_config(configuration)
    fixed = _fixed_plan()
    output = Path(config["output_directory"])
    config = {**config, "seeds": fixed["seeds"], "budget": fixed["budget"], "tasks_directory": str(output / "tasks")}
    output.mkdir(mode=0o700)
    _write_json(output / "config.json", config)
    records, active = [], {"phase": "preflight"}
    seconds = sum(fixed["limits"][key] for key in ("preflight_seconds", "evaluation_seconds", "finalization_seconds"))
    try:
        with overall_deadline(seconds):
            probes = {"output": build_report(output), "cache": build_report(Path(config["cache_dir"]))}
            _write_json(output / "runtime-probe.json", probes)
            if any(report["preflight_failures"] for report in probes.values()):
                raise RuntimeError("Runtime resource preflight failed; inspect runtime-probe.json")
            verify_dependencies(config["harbor_target"])
            pinned_snapshot(config["cache_dir"], local_files_only=True)
            stage_tasks(output / "tasks", reference_manifest=Path(config["reference_manifest"]))
            if preflight(
                Path(config["reference_manifest"]),
                output / "reference-preflight",
                fixed["limits"]["preflight_seconds"],
            ):
                raise RuntimeError("Full trusted reference preflight failed; no model trial was started")
            evidence = output / "reference-preflight"
            phases = json.loads((evidence / "phases.json").read_text())
            if phases != [
                {"phase": name, "returncode": 0}
                for name in ("topk-smoke", "contours-smoke", "public-smoke", "topk-full", "contours-full")
            ]:
                raise RuntimeError("Every full reference and public runtime phase must pass before scoring")
            _write_json(
                output / "reference-evidence.json",
                {path.name: _file_digest(path) for path in sorted(evidence.glob("*.json"))},
            )
            episode_budget = EpisodeBudget(**fixed["budget"])
            settings = InferenceSettings(
                cache_dir=config["cache_dir"],
                adapter=config["adapter"],
                max_prompt_tokens=episode_budget.prompt_tokens,
                max_new_tokens=episode_budget.action_tokens,
            )
            policy = "base" if settings.adapter is None else "trained"
            controller = SubprocessPolicy(settings, output / "identity-checks" / policy)
            identity = controller.identify(time.monotonic() + IDENTITY_TIMEOUT_SECONDS)
            if (
                identity.get("model") != MODEL
                or identity.get("revision") != REVISION
                or identity.get("settings_sha256") != settings_fingerprint(settings)
                or identity.get("adapter") != settings.adapter
                or identity.get("adapter_files_sha256") != config["adapter_sha256"]
            ):
                raise ValueError("Policy identity differs from the pinned model and selected adapter")
            _write_json(output / f"{policy}-identity.json", identity)
            _write_json(output / "adapter-hashes.json", {policy: config["adapter_sha256"]})
            runtime = _runtime_config(config, {policy: settings})
            _write_json(output / "frozen-config.json", runtime)
            plan = {
                "version": 1,
                "mode": "single-model",
                "metric": fixed["metric"],
                "tasks": {task: task_spec(task) for task in fixed["tasks"]},
                "seeds": fixed["seeds"],
                "budget": asdict(_budget(config, settings)),
                "config_sha256": _digest(runtime),
                "overall_timeout_seconds": seconds,
                "artifacts": _artifact_hashes(config, policy),
                "entries": [
                    {"task": task, "seed": seed, "policy": policy}
                    for seed in fixed["seeds"]
                    for task in fixed["tasks"]
                ],
            }
            plan["fingerprint"] = _digest(plan)
            _write_json(output / "plan.json", plan)

            def verify():
                if (
                    json.loads((output / "config.json").read_text()) != config
                    or json.loads((output / "plan.json").read_text()) != plan
                    or _artifact_hashes(config, policy) != plan["artifacts"]
                    or _runtime_config(config, {policy: settings}) != runtime
                    or adapter_fingerprints(settings.adapter) != config["adapter_sha256"]
                ):
                    raise ValueError("Frozen scoring inputs or runtime changed")
                verify_dependencies(config["harbor_target"])
                if controller.identify(time.monotonic() + IDENTITY_TIMEOUT_SECONDS) != identity:
                    raise ValueError("Frozen policy identity changed")

            for index, entry in enumerate(plan["entries"]):
                active = {"phase": "episode", "ordinal": index, **entry}
                verify()
                if WORKSPACE.exists() or WORKSPACE.is_symlink():
                    raise RuntimeError("Candidate workspace remains occupied; abort without another trial")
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
                    "policy": asdict(settings),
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
                    settings=settings,
                    timeout=episode_budget.wall_seconds
                    + runtime["grade_timeout_seconds"]
                    + ORCHESTRATION_ALLOWANCE_SECONDS,
                )
                response, family = _load_trial(directory)
                _verify_episode(response, entry, identity, episode_budget)
                capture = response["submission"]
                record = build_record(
                    response["graded_result"],
                    plan=plan,
                    policy=policy,
                    seed=entry["seed"],
                    source_sha256=capture["sha256"] if capture["status"] == "eligible" else None,
                    family_score=family,
                )
                if response["harbor"]["verifier_result"]["rewards"] != {"reward": record["family_score"]["score"]}:
                    raise ValueError("Native Harbor reward differs from independently verified protected evidence")
                verify()
                if WORKSPACE.exists() or WORKSPACE.is_symlink():
                    raise RuntimeError("Candidate workspace was not removed; abort scoring")
                _write_json(directory / "record.json", record)
                records.append(record)
            verify()
            # Re-read saved records so the emitted aggregate is backed by those exact artifacts.
            if [
                json.loads((output / f"trial-{index:04d}/record.json").read_text()) for index in range(len(records))
            ] != records:
                raise ValueError("Saved protected records changed before aggregation")
            summary = summarize_model(plan, records)
            summary["artifacts"] = {
                "plan": "plan.json",
                "identity": f"{policy}-identity.json",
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
                "action": "abort_no_retry_no_score",
            },
        )
        raise


@cleanup_on_termination()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    if not args.config.is_absolute() or args.config != args.config.resolve() or args.config.stat().st_mode & 0o077:
        raise ValueError("The scoring configuration must be canonical, absolute, and owner-only (mode 600)")
    os.umask(0o077)
    summary = run_scoring(json.loads(_read_regular(args.config, 65536)))
    sys.stdout.write(json.dumps(summary, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
