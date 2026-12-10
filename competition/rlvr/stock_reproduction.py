"""Validate one clean base/head stock-Halo reproduction pair in the Halo Linux image.

The fixed configuration binds public inputs and source revisions to one absolute deadline.
The supervisor installs nothing and uses no credentials, job API or upload API.
"""

import argparse
import ast
import contextlib
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import signal
import stat
import sys
import time
from pathlib import Path, PurePosixPath

BASE = "d18283633f241412d888c2d9a3c3858698be38bd"
BASE_URL = "https://github.com/whitecircle/halo.git"
HEAD_URL = "https://github.com/aseembits93/halo.git"
REVIEWED_COMMAND_SHA = "8b4ec1962e5eebc766f50651b67b1d0cc4ddd57ef668168501e7eefb8c304828"
REVIEWED_COMMAND_AST_SHA = "5cf2505625cdc02990594b81e195d195262aafd407c1bc69e83b7ed67fa2ae2f"
PROBES_SHA = "c020d697f10cb6d026abab2b7d02f157c6c213ae350291017e6a7bf9ed27bcb6"
PUBLIC_REPO = "codecodes123/halo-cuda-first-action-rlvr"
FILES = {"groups.jsonl", "training.yaml", "validation.json", "qwen_action.jinja", "first-action-tokens.json"}
PHASE_SECONDS = {"prepare": 1200, "base": 2700, "head": 2700, "finalization": 600}
INNER_PHASES = ("public-download", "token-audit", "stock-training", "checkpoint-and-reload")
PROBE_CASES = (
    "alarm-during-timeout-cleanup",
    "leader-exit-with-lingering-descendant",
    "normal-exit-retains-deadline",
    "signal-during-process-startup",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unique_pairs(items):
    result = {}
    for key, value in items:
        require(key not in result, "Duplicate JSON key")
        result[key] = value
    return result


def read(path, cap=1024**2):
    info = path.lstat()
    require(
        path == path.resolve()
        and stat.S_ISREG(info.st_mode)
        and info.st_uid == 0
        and not info.st_mode & 0o077
        and info.st_size <= cap,
        "Require a bounded canonical root-owned private file",
    )
    return path.read_bytes()


def parsed(data):
    return json.loads(
        data,
        object_pairs_hook=unique_pairs,
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Nonfinite JSON")),
    )


def write(path, value):
    with path.open("x") as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def directory(path):
    require(
        path.is_absolute()
        and path == path.resolve()
        and path.is_dir()
        and path.stat().st_uid == 0
        and stat.S_IMODE(path.stat().st_mode) == 0o700,
        "Require an existing canonical private root-owned directory",
    )
    return path


def validate_config(config):
    require(
        set(config)
        == {
            "schema",
            "base_revision",
            "head_revision",
            "public_dataset",
            "public_revision",
            "public_files_sha256",
            "token_arrays_sha256",
            "code",
            "phase_seconds",
            "competition_test_paths",
        },
        "Exact frozen outer config required",
    )
    require(
        type(config["schema"]) is int and config["schema"] == 1 and config["base_revision"] == BASE,
        "Wrong schema/base",
    )
    require(
        re.fullmatch(r"[0-9a-f]{40}", config["head_revision"] or "")
        and config["head_revision"] != BASE
        and re.fullmatch(r"[0-9a-f]{40}", config["public_revision"] or ""),
        "Actual public head/data commits are required",
    )
    require(
        config["public_dataset"] == PUBLIC_REPO
        and set(config["public_files_sha256"]) == FILES
        and all(
            isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
            for value in [*config["public_files_sha256"].values(), config["token_arrays_sha256"]]
        ),
        "Every public input/token hash must be measured",
    )
    require(config["phase_seconds"] == PHASE_SECONDS, "Keep the fixed 20/45/45/10 minute allocation")
    tests = config["competition_test_paths"]
    require(
        isinstance(tests, list) and tests and len(tests) == len(set(tests)),
        "Root must freeze the applicable touched competition tests",
    )
    for name in tests:
        path = PurePosixPath(name)
        require(
            isinstance(name, str)
            and not path.is_absolute()
            and ".." not in path.parts
            and path.parts[:3] == ("tests", "cpu", "competition")
            and path.name.startswith("test_")
            and path.suffix == ".py"
            and str(path) == name,
            "Only explicit touched competition CPU test files are allowed",
        )
    require(set(config["code"]) == {"driver", "command", "probes"}, "Only the three authored source files are allowed")
    for row in config["code"].values():
        require(
            set(row) == {"path", "sha256", "bytes"} and isinstance(row["path"], str),
            "Code identity requires path/hash/size",
        )
        name = PurePosixPath(row["path"])
        require(
            not name.is_absolute()
            and ".." not in name.parts
            and str(name) == row["path"]
            and name.parts[:2] == ("competition", "rlvr")
            and name.suffix == ".py"
            and re.fullmatch(r"[0-9a-f]{64}", row["sha256"] or "")
            and type(row["bytes"]) is int
            and 0 < row["bytes"] < 256 * 1024,
            "Invalid authored source identity",
        )
    require(len({row["path"] for row in config["code"].values()}) == 3, "Source roles cannot alias")


def validate_command(data, config):
    tree = ast.parse(data)
    values = {}
    editable = {"PUBLIC_REVISION", "EXPECTED", "TOKEN_ARRAYS_SHA256"}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in editable:
                require(name not in values, "Repeated measured constant")
                values[name] = ast.literal_eval(node.value)
                node.value = ast.Constant(value="MEASURED_INPUT_CONSTANT")
    require(
        digest(ast.dump(tree, include_attributes=False).encode()) == REVIEWED_COMMAND_AST_SHA,
        "Stock command changed beyond the three permitted measured constants",
    )
    require(
        values
        == {
            "PUBLIC_REVISION": config["public_revision"],
            "EXPECTED": config["public_files_sha256"],
            "TOKEN_ARRAYS_SHA256": config["token_arrays_sha256"],
        },
        "Command constants differ from frozen config",
    )


def validate_probe_report(report, command_sha256):
    """Require the actual Linux lifecycle cases, including both startup signals and clean child masks."""
    require(
        report["passed"] is True
        and report["linux_subreaper_validated"] is True
        and report["draft_sha256"] == command_sha256
        and report["probe_sha256"] == PROBES_SHA,
        "Linux lifecycle probe identity or completion differs",
    )
    cases = report["cases"]
    require(
        isinstance(cases, list)
        and [case["case"] for case in cases] == list(PROBE_CASES)
        and all(
            case["passed"] is True
            and case["group_gone"] is True
            and case["linux_subreaper_exercised"] is True
            and case["halo_or_torch_modules"] == []
            for case in cases
        ),
        "Every fixed Linux lifecycle case must pass with its fixture group gone",
    )
    require(
        cases[-1]["observed"]
        == [
            {
                "signal": "SIGALRM",
                "original_error": "TimeoutError",
                "child_managed_mask_clear": True,
                "group_gone": True,
            },
            {
                "signal": "SIGTERM",
                "original_error": "SystemExit",
                "child_managed_mask_clear": True,
                "group_gone": True,
            },
        ],
        "Startup signal propagation, child signal mask or cleanup was not verified",
    )


def recover_adopted(helper):
    """Failure-only bounded cleanup of our own adopted descendant groups; never permit another arm."""
    groups = set()
    record = {"observed_groups": [], "forced_kill": False, "groups_gone": False}
    with helper.shield_cleanup():
        for number, seconds in (
            (signal.SIGTERM, helper.CLEANUP_TERM_SECONDS),
            (signal.SIGKILL, helper.CLEANUP_KILL_SECONDS),
        ):
            deadline = time.monotonic() + seconds
            signaled = set()
            while True:
                children = helper.owned_children()
                for row in children:
                    group = row["process_group"]
                    require(
                        group > 1 and group != os.getpgrp(),
                        "Cannot safely signal an unexpected supervisor-shared process group",
                    )
                    groups.add(group)
                alive = {group for group in groups if helper.group_exists(group)}
                if not children and not alive:
                    record.update(observed_groups=sorted(groups), groups_gone=True)
                    return record
                for group in alive - signaled:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(group, number)
                    signaled.add(group)
                    if number == signal.SIGKILL:
                        record["forced_kill"] = True
                if time.monotonic() >= deadline:
                    break
                time.sleep(min(0.05, max(0, deadline - time.monotonic())))
    record["observed_groups"] = sorted(groups)
    raise RuntimeError(
        "Adopted process groups survived bounded TERM/KILL/reaping; abort this container job: " + str(record)
    )


def clean_environment(work, runtime_tmp):
    keep = (
        "PATH",
        "LD_LIBRARY_PATH",
        "CUDA_HOME",
        "CUDA_PATH",
        "CUDA_VISIBLE_DEVICES",
        "NVIDIA_VISIBLE_DEVICES",
        "NVIDIA_DRIVER_CAPABILITIES",
        "LANG",
        "LC_ALL",
        "TRITON_CUDACRT_PATH",
        "TRITON_CUDART_PATH",
        "TRITON_CUOBJDUMP_PATH",
        "TRITON_CUPTI_INCLUDE_PATH",
        "TRITON_CUPTI_LIB_PATH",
        "TRITON_NVDISASM_PATH",
        "TRITON_PTXAS_PATH",
    )
    environment = {key: os.environ[key] for key in keep if key in os.environ}
    environment.update(
        HOME=str(work / "home"),
        HF_HOME=str(work / "home/hf"),
        TMPDIR=runtime_tmp["path"],
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1",
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL="/dev/null",
        GIT_TERMINAL_PROMPT="0",
        GIT_ASKPASS="/bin/false",
        SSH_ASKPASS="/bin/false",
        RLVR_REPRO_SCRATCH=str(work / "runs"),
    )
    return environment


def import_helper(path):
    spec = importlib.util.spec_from_file_location("reviewed_stock_command", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # Its guarded main is not called; top-level imports are stdlib only.
    return module


def verify_run(run, commit, cache_state, config, helper):
    require(
        not (run / "incomplete.json").exists() and not (run / "forced-kill.json").exists(), "The literal run failed"
    )
    completed = parsed(read(run / "completed.json"))
    require(
        completed["status"] == "complete"
        and completed["source_revision"] == commit
        and completed["updates"] == 3
        and completed["task_evaluation_performed"] is False
        and completed["elapsed_seconds"] <= 2700,
        "Incomplete or over-budget literal run",
    )
    for name, expected in completed["evidence_sha256"].items():
        require(
            Path(name).name == name and digest(read(run / name, 16 * 1024**2)) == expected,
            "Completed evidence digest mismatch",
        )
    require(
        {"runtime-temp.json", "runtime-temp-cleanup.json"} <= completed["evidence_sha256"].keys(),
        "Completed temporary-directory evidence is missing",
    )
    temporary = parsed(read(run / "runtime-temp.json"))
    disposition = parsed(read(run / "runtime-temp-cleanup.json"))
    require(
        disposition["allocation"] == temporary
        and disposition["cleanup_verified"] is True
        and disposition["disposition"] in {"removed", "retained"},
        "Temporary-directory cleanup is unverified",
    )
    for phase in INNER_PHASES:
        cleanup = parsed(read(run / (phase + "-cleanup.json")))
        status = parsed(read(run / (phase + "-status.json")))
        require(
            cleanup["group_gone"] is True
            and cleanup["forced_kill"] is False
            and cleanup["error"] is None
            and not helper.group_exists(cleanup["process_group"])
            and status["exit_code"] == 0
            and status["failure"] is None,
            "Inner phase cleanup is missing, unsuccessful or unverified",
        )
    require(not helper.owned_children(), "Adopted descendants remain after literal command; abort the entire job")
    cache = parsed(read(run / "public-cache.json"))
    inputs = parsed(read(run / "inputs.json"))
    tokens = parsed(read(run / "token-audit.json"))
    trainer = parsed(read(run / "trainer-evidence.json", 16 * 1024**2))
    reload = parsed(read(run / "reload.json"))
    require(
        cache["initial_state"] == cache_state and (cache_state != "cold" or not cache["initial_top_level_entries"]),
        "Wrong cold/warm cache evidence",
    )
    require(
        inputs["public_revision"] == config["public_revision"]
        and inputs["files_sha256"] == config["public_files_sha256"]
        and inputs["token_arrays_sha256"] == config["token_arrays_sha256"]
        and tokens["status"] == "passed"
        and tokens["mismatches"] == 0
        and tokens["retained_rows"] == completed["retained_rows"]
        and trainer["changed_tensors_after_first_step"]
        and reload["finite_logits"] is True,
        "Literal training evidence differs",
    )
    gradients = trainer["gradient_norms"]
    require(
        [row["step"] for row in gradients] == [1, 2, 3]
        and all(math.isfinite(row["grad_norm"]) and row["grad_norm"] > 0 for row in gradients),
        "Three nonzero finite updates required",
    )
    return {
        "completed": completed,
        "inputs": inputs,
        "token_audit": tokens,
        "cache": cache,
        "prefetch": parsed(read(run / "prefetch-status.json")),
        "gradient_norms": gradients,
        "changed_tensors": trainer["changed_tensors_after_first_step"],
        "reload": reload,
        "checkpoint_inventory": trainer["checkpoint_files"],
        "runtime_temp": temporary,
        "runtime_temp_cleanup": disposition,
    }


def preserve_run(run, destination):
    destination.mkdir(mode=0o700)
    chosen = [path for path in run.iterdir() if path.is_file() and path.suffix in {".json", ".yaml", ".log", ".py"}]
    chosen.extend((run / "inputs").iterdir())
    for step in (1, 2, 3):
        chosen.extend(
            run / "checkpoints" / f"checkpoint-{step}" / name
            for name in ("trainer_state.json", "adapter_config.json", "adapter_model.safetensors")
        )
    inventory = {}
    for path in chosen:
        require(path.is_file() and not path.is_symlink(), "Missing or nonregular retained evidence")
        relative = path.relative_to(run)
        target = destination / relative
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        target.chmod(0o600)
        with target.open("rb") as stream:
            inventory[str(relative)] = {
                "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                "bytes": target.stat().st_size,
            }
    write(destination / "retained-inventory.json", inventory)
    return inventory


def preserve_incomplete(runs, destination):
    destination.mkdir(mode=0o700)
    inventory = {}
    for run in sorted(runs.glob("halo-reproduce-*")):
        for path in sorted(run.iterdir()):
            if not path.is_file() or path.is_symlink() or path.suffix not in {".json", ".yaml", ".log", ".py"}:
                continue
            require(path.stat().st_size <= 64 * 1024**2, "Partial evidence exceeds bounded text limit")
            relative = path.relative_to(runs)
            target = destination / relative
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            target.chmod(0o600)
            inventory[str(relative)] = {"sha256": digest(target.read_bytes()), "bytes": target.stat().st_size}
    write(
        destination / "inventory.json",
        {"scope": "partial text evidence only; no completion or checkpoint selection inferred", "files": inventory},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Defaults to this bootstrap input_root/reproduction/config.json")
    args = parser.parse_args()
    require(
        sys.platform.startswith("linux") and sys.version_info[:2] == (3, 12) and os.geteuid() == 0,
        "Use root Python 3.12 in the stock Halo Linux image",
    )
    os.umask(0o077)
    outputs = directory(Path(os.environ["RLVR_OUTPUT_DIR"]))
    launch = parsed(read(outputs / "launch.json"))
    inputs = parsed(read(outputs / "inputs.json"))
    source = Path(launch["halo_source"]).parents[1]
    require(source.name == launch["source_revision"] and source == source.resolve(), "Bootstrap source mismatch")
    require(
        set(inputs) == {"schema", "repo_id", "revision", "files", "input_root"}
        and type(inputs["schema"]) is int
        and inputs["schema"] == 1
        and re.fullmatch(r"[0-9a-f]{40}", inputs["revision"] or ""),
        "Require the exact immutable bootstrap input record",
    )
    input_root = directory(Path(inputs["input_root"]))
    require(
        (args.config is None or args.config == input_root / "reproduction/config.json") and len(inputs["files"]) == 1,
        "Stage only the frozen JSON config through job_inputs",
    )
    row = inputs["files"][0]
    config_bytes = read(input_root / "reproduction/config.json")
    require(
        row["destination"] == "reproduction/config.json"
        and row["bytes"] == len(config_bytes)
        and row["sha256"] == digest(config_bytes)
        and inputs["repo_id"] == launch["repo"],
        "Config differs from bootstrap input binding",
    )
    config = parsed(config_bytes)
    validate_config(config)
    require(config["head_revision"] == launch["source_revision"], "Launch the exact declared final public source")
    end = launch["cancel_at_unix"]
    require(
        type(end) in (int, float) and math.isfinite(end) and 0 < end - time.time() <= 7200,
        "Invalid 120-minute absolute reservation deadline",
    )
    origin = end - 7200
    boundaries = {"prepare": origin + 1200, "base": origin + 3900, "head": origin + 6600, "finalization": end}
    require(time.time() < boundaries["prepare"], "Image startup exhausted the fixed preparation allocation")
    result = outputs / "stock-reproduction"
    result.mkdir(mode=0o700)
    work = Path(launch["scratch"]) / ("stock-reproduction-" + launch["reservation_id"])
    require(
        work == work.resolve()
        and not work.exists()
        and not work.is_relative_to(source)
        and not work.is_relative_to(outputs),
        "Use fresh external work/cache directories",
    )
    work.mkdir(mode=0o700)
    for name in ("home", "home/hf", "runs", "authored", "checkouts"):
        (work / name).mkdir(mode=0o700)
    code = {}
    for role, entry in config["code"].items():
        path = source / entry["path"]
        require(
            path == path.resolve() and path.is_file() and path.stat().st_uid == 0,
            "Authored source must be a regular staged root-owned file",
        )
        data = path.read_bytes()
        require(len(data) == entry["bytes"] and digest(data) == entry["sha256"], "Authored source hash/size changed")
        code[role] = data
        (work / "authored" / (role + ".py")).write_bytes(data)
    require(
        Path(__file__).resolve() == source / config["code"]["driver"]["path"],
        "Execute this exact declared committed driver",
    )
    validate_command(code["command"], config)
    require(digest(code["probes"]) == PROBES_SHA, "Use the reviewed lifecycle probes")
    helper = import_helper(work / "authored/command.py")
    helper.adopt_descendants()
    environment = None
    runtime_tmp = None
    temp_finished = False
    signal.signal(signal.SIGTERM, helper.interrupted)
    signal.signal(signal.SIGINT, helper.interrupted)
    signal.signal(signal.SIGALRM, helper.phase_deadline)
    signal.setitimer(signal.ITIMER_REAL, max(0.001, end - time.time() - 60))
    phase = "prepare"
    operation = 0
    reports = {}

    def execute(argv, cwd, label, timeout):
        nonlocal operation
        operation += 1
        operation_name = f"{operation:03d}-{label}"
        old = Path.cwd()
        try:
            os.chdir(cwd)
            helper.launch(argv, result, operation_name, environment, timeout)
        finally:
            os.chdir(old)
        require(not helper.owned_children(), "Unverified descendant cleanup; abort the whole job")
        return (result / (operation_name + ".log")).read_text()

    def prep(argv, cwd, label):
        remaining = boundaries["prepare"] - time.time() - 60
        require(remaining > 0, "Preparation deadline reached")
        return execute(argv, cwd, label, remaining)

    try:
        with helper.defer_signals(disarm_alarm=False) as startup:
            runtime_tmp = helper.create_runtime_tmp()
            write(result / "runtime-temp.json", runtime_tmp)
        helper.propagate_startup_signals(startup)
        environment = clean_environment(work, runtime_tmp)
        os.environ.clear()
        os.environ.update(environment)
        write(
            result / "protocol.json",
            {
                "schema": 1,
                "config": config,
                "launch": launch,
                "bootstrap_config_sha256": digest(config_bytes),
                "phase_boundaries_unix": boundaries,
                "reviewed_command_template_sha256": REVIEWED_COMMAND_SHA,
                "literal_command_sha256": digest(code["command"]),
                "public_fetch_only": True,
                "maximum_micro_usd_at_recorded_rate": 9999960,
                "budget_status": "predeclared ceiling, not billed cost",
            },
        )
        gpu = prep(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], work, "gpu-identity"
        )
        require(len(gpu.strip().splitlines()) == 1 and "H200" in gpu, "Exactly one H200 is required")
        require(
            not prep(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], work, "gpu-idle"
            ).strip(),
            "GPU must be idle before preparation",
        )
        require(shutil.disk_usage(work).free >= 70 * 1024**3, "Require 70 GiB free before source/model staging")
        for role, url, commit in (("base", BASE_URL, BASE), ("head", HEAD_URL, config["head_revision"])):
            checkout = work / "checkouts" / role
            prep(["git", "-c", "core.hooksPath=/dev/null", "init", str(checkout)], work, role + "-init")
            prep(
                ["git", "-C", str(checkout), "-c", "core.hooksPath=/dev/null", "fetch", "--no-tags", url, commit],
                work,
                role + "-public-fetch",
            )
            prep(
                ["git", "-C", str(checkout), "-c", "core.hooksPath=/dev/null", "checkout", "--detach", commit],
                work,
                role + "-checkout",
            )
            require(
                prep(["git", "rev-parse", "HEAD"], checkout, role + "-commit").strip() == commit,
                "Public commit mismatch",
            )
            require(
                not prep(["git", "status", "--porcelain", "--untracked-files=all"], checkout, role + "-clean").strip(),
                "Checkout is dirty",
            )
        head = work / "checkouts/head"
        prep(["git", "merge-base", "--is-ancestor", BASE, config["head_revision"]], head, "public-head-ancestry")
        require(
            not prep(
                [
                    "git",
                    "diff",
                    "--name-only",
                    BASE,
                    config["head_revision"],
                    "--",
                    "halo",
                    "scripts/training/grpo/offline.py",
                    "pyproject.toml",
                    "uv.lock",
                ],
                head,
                "unchanged-stock-source",
            ).strip(),
            "Stock Halo/core/dependency source differs",
        )
        for entry in config["code"].values():
            require(
                digest((head / entry["path"]).read_bytes()) == entry["sha256"],
                "Public head differs from staged authored source",
            )
        for name in config["competition_test_paths"]:
            test = head / name
            require(
                test.is_file() and test == test.resolve(),
                "A predeclared touched test is missing from clean public HEAD",
            )
        prep(["ruff", "check", "."], head, "head-full-ruff")
        prep([sys.executable, "-m", "pytest", "-m", "cpu", "tests/cpu/conventions"], head, "head-full-conventions")
        prep(
            [sys.executable, "-m", "pytest", "-m", "cpu", *config["competition_test_paths"]],
            head,
            "head-touched-competition",
        )
        prep(
            [
                sys.executable,
                "-B",
                str(work / "authored/probes.py"),
                "--draft",
                str(work / "authored/command.py"),
                "--output",
                str(result / "linux-cleanup-probes"),
            ],
            work,
            "linux-cleanup-probes",
        )
        probe = parsed(read(result / "linux-cleanup-probes/report.json"))
        validate_probe_report(probe, digest(code["command"]))
        require(
            not prep(
                ["git", "status", "--porcelain", "--untracked-files=all"], head, "head-clean-after-gates"
            ).strip(),
            "Preparation gates changed clean HEAD",
        )
        require(not (work / "runs/public-hub").exists(), "No corpus/model prefetch is allowed during preparation")
        literal = [sys.executable, "-c", code["command"].decode()]
        write(
            result / "literal-argv.json",
            {
                "argv": literal,
                "environment": {"RLVR_REPRO_SCRATCH": str(work / "runs")},
                "same_for_base_and_head": True,
            },
        )
        for role, commit, cache in (("base", BASE, "cold"), ("head", config["head_revision"], "warm")):
            phase = role
            require(
                time.time() + 2700 <= boundaries[role],
                "Insufficient time for a complete literal 45-minute command; no shortened run",
            )
            before = set((work / "runs").glob("halo-reproduce-*"))
            execute(literal, work / "checkouts" / role, role + "-literal", 2700)
            require(time.time() <= boundaries[role], "Literal command exceeded its absolute phase boundary")
            created = set((work / "runs").glob("halo-reproduce-*")) - before
            require(len(created) == 1, "Expected one new literal-command run")
            run = created.pop()
            reports[role] = verify_run(run, commit, cache, config, helper)
            preserve_run(run, result / role)
        phase = "finalization"
        require(
            reports["base"]["inputs"]["files_sha256"] == reports["head"]["inputs"]["files_sha256"]
            and reports["base"]["completed"]["retained_rows"] == reports["head"]["completed"]["retained_rows"],
            "Pair used different corpus inputs",
        )
        require(
            time.time() < end - 60 and not helper.owned_children(),
            "Finalization deadline or descendant cleanup failed",
        )
        with helper.defer_signals(disarm_alarm=False) as finalization:
            write(result / "runtime-temp-cleanup.json", helper.finish_runtime_tmp(runtime_tmp, verified=True))
            temp_finished = True
        helper.propagate_startup_signals(finalization)
        write(
            result / "completed.json",
            {
                "schema": 1,
                "status": "complete",
                "base_revision": BASE,
                "head_revision": config["head_revision"],
                "public_revision": config["public_revision"],
                "literal_command_sha256": digest(code["command"]),
                "reports": reports,
                "runtime_temp_evidence_sha256": {
                    name: digest(read(result / name)) for name in ("runtime-temp.json", "runtime-temp-cleanup.json")
                },
                "completed_at_unix": time.time(),
                "task_evaluation_performed": False,
                "comparison": "Both complete fixed recipes verified; adapter hashes and numeric results retained without asserting bitwise determinism.",
            },
        )
    except BaseException as error:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if runtime_tmp is not None and not temp_finished:
            try:
                with helper.shield_cleanup():
                    write(result / "runtime-temp-cleanup.json", helper.finish_runtime_tmp(runtime_tmp, verified=False))
            except BaseException as receipt_error:
                error.add_note(f"Temporary-directory retention receipt failed: {receipt_error}")
        cleanup = {"groups_gone": False}
        try:
            cleanup = recover_adopted(helper)
        except BaseException as cleanup_error:
            cleanup["error"] = f"{type(cleanup_error).__name__}: {cleanup_error}"
        write(result / "adopted-descendant-cleanup.json", cleanup)
        children = helper.owned_children()
        if cleanup.get("groups_gone") and not children:
            try:
                preserve_incomplete(work / "runs", result / "incomplete-runs")
            except Exception as evidence_error:
                write(
                    result / "failure-preservation-error.json",
                    {"error": f"{type(evidence_error).__name__}: {evidence_error}"},
                )
        write(
            result / "incomplete.json",
            {
                "status": "incomplete",
                "phase": phase,
                "error": f"{type(error).__name__}: {error}",
                "abort_remaining_runs": True,
                "adopted_children": children,
                "adopted_cleanup": cleanup,
                "isolation_verified": False,
                "cleanup_scope": "Failure path is not certified; live adopted descendants are reported separately.",
                "instruction": "Terminate this job; no retry or later arm after failure.",
            },
        )
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    main()
