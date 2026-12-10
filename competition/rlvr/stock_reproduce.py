"""Run the fixed corrected-study recipe through stock Halo from either clean checkout.

Use the stock Halo image. The same literal body runs on the competition base and head.
"""

import contextlib
import ctypes
import errno
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

PUBLIC_REPO = "codecodes123/halo-cuda-first-action-rlvr"
PUBLIC_REVISION = "24cb5d55bf413e1109a68b35b1a8cfdca7c78559"
EXPECTED = {
    "groups.jsonl": "fd13c69c308b641c3e958992d43c182627af011b0c0202061893d01633985b11",
    "training.yaml": "77cc3ebf78903a59ce86a1fd38135b7b7dc55faa1cd1fdfeaa008e6b54e90908",
    "validation.json": "8fb7722bd665b3767ca092051e43cf1f4997430cf8d35c1acef8ce1cbae5b704",
    "qwen_action.jinja": "ae788a4ad5302c8c6cb4bf6fd00b1f0af5407a317a532c04e5d1f86fe8b55c28",
    "first-action-tokens.json": "d03e778143709eae113a114eb71a6a447372f42f639858c8adeefd2582f98495",
}
PLAN_SHA256 = "7164c8de02af6c24dac39dd757785eaa2e8387fb120b6d2138cc0685a2d3f4b9"
TASK_PROFILE = "scaffolded-v2"
CORRECTED_SEEDS = [
    [610001, 610101, 610201, 610301],
    [620001, 620101, 620201, 620301],
    [611001, 611101, 611201, 611301],
    [621001, 621101, 621201, 621301],
]
CORRECTED_TASKS = ["train-affine-int", "train-row-total", "train-affine-int", "train-row-total"]
TOKEN_ARRAYS_SHA256 = "53cd41df7333e8eb158ca592c16bcbca90124d0f3c251a79737ee85e412b788b"
BASE_COMMIT = "d18283633f241412d888c2d9a3c3858698be38bd"
SCRIPT_SHA256 = "71656a9f07ff5f86b98cae045a0fef5268fa0d46d244a9d3ba568c800159c937"
MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
REVISION = "c03e6d358207e414f1eca0bb1891e29f1db0e242"

DOWNLOAD = r"""
import hashlib
import json
from pathlib import Path
import shutil
import sys

from huggingface_hub import hf_hub_download, snapshot_download
from ruamel.yaml import YAML

request = json.loads(Path(sys.argv[1]).read_text())
run = Path(request["run"])
cache = Path(request["cache_dir"])
for name, expected in request["expected"].items():
    downloaded = hf_hub_download(request["repo"], filename="reproduction/" + name,
        repo_type="dataset", revision=request["revision"], token=False, cache_dir=cache)
    destination = run / "inputs" / name
    shutil.copyfile(downloaded, destination)
    with destination.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Published input digest differs: " + name)
snapshot = snapshot_download(request["model"], revision=request["model_revision"], token=False, cache_dir=cache)
frozen = YAML(typ="safe").load(run / "inputs/training.yaml")
(run / "download-result.json").write_text(json.dumps({"snapshot": snapshot, "frozen": frozen},
    indent=2, allow_nan=False) + "\n")
"""

AUDIT = r"""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

from datasets import Dataset
from ruamel.yaml import YAML
from transformers import AutoConfig, AutoTokenizer, GenerationConfig
import halo
from halo.configs.parser import HaloArgumentParser
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.data.turn_markers import resolve_eos_token_ids
from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints.data_setup import load_script_datasets
from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
from scripts.training.grpo.offline import render_offline_grpo_row

run, snapshot = Path(sys.argv[1]), sys.argv[2]
if not Path(halo.__file__).resolve().is_relative_to(Path.cwd()):
    raise ValueError("The active Halo package must come from this clean checkout")
recipe = YAML(typ="safe").load(run / "training.yaml")
HaloArgumentParser((OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments)).parse_dict(recipe)
inputs = run / "inputs"
audit = json.loads((inputs / "validation.json").read_text())
ledger = json.loads((inputs / "first-action-tokens.json").read_text())
rows = [json.loads(line) for line in (inputs / "groups.jsonl").read_text().splitlines()]
tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
tokenizer.chat_template = (inputs / "qwen_action.jinja").read_text()
config = AutoConfig.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
generation = GenerationConfig.from_pretrained(snapshot, local_files_only=True)
eos = resolve_eos_token_ids(tokenizer, config, generation)
backend = json.loads(tokenizer.backend_tokenizer.to_str())
backend.pop("padding", None)
backend.pop("truncation", None)
identity = {"schema": 1, "backend": backend, "special_tokens": tokenizer.special_tokens_map,
            "chat_template": tokenizer.chat_template, "padding_side": tokenizer.padding_side,
            "truncation_side": tokenizer.truncation_side}
fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
args = SimpleNamespace(dataset=[str(inputs / "groups.jsonl")], test_size=None, dataset_ratio=None,
                       tools_field=None, reasoning_effort_field=None)
splits, presharded = load_script_datasets(args, ParallelismConfig(world_size=1, gpus_per_node=1, nvlink_domain_size=1),
                                        conversation_field="prompt")
if presharded or not isinstance(splits["train"], Dataset) or list(splits["train"]) != rows:
    raise ValueError("Stock loader changed rows or sampled-completion markers")

def tokenize(row, drop):
    rendered = render_offline_grpo_row(copy.deepcopy(row), tokenizer, tools_field=None, reasoning_effort_field=None)
    return tokenize_offline_grpo_rows({key: [value] for key, value in rendered.items()}, [0], processing_class=tokenizer,
        max_prompt_length=recipe["max_prompt_length"], max_completion_length=recipe["max_completion_length"],
        advantage_method=recipe["advantage_method"], best_completion_emphasis=recipe["best_completion_emphasis"],
        eos_token_ids=eos, drop_degenerate_groups=drop)

retained = 0
for group_index, (row, saved, original) in enumerate(zip(rows, ledger["groups"], audit["groups"], strict=True)):
    if saved["tokenizer_sha256"] != fingerprint or original["tokenizer_sha256"] != fingerprint:
        raise ValueError("Tokenizer fingerprint differs from actual collection")
    tokens = tokenize(row, False)
    for index, episode in enumerate(saved["episodes"]):
        completion = row["completions"][index]
        if (len(completion) != 1 or completion[0].get("sampled_completion") is not True
            or completion[0]["content"] != tokenizer.decode(episode["completion_ids"], skip_special_tokens=False,
                                                            clean_up_tokenization_spaces=False)):
            raise ValueError("Published completion differs from recorded raw decoded sample")
        for column, recorded in (("prompt_input_ids", "prompt_ids"), ("completion_input_ids", "completion_ids")):
            observed, expected = tokens[column][index], episode[recorded]
            if observed != expected:
                mismatches = [i for i, (a, b) in enumerate(zip(observed, expected)) if a != b]
                raise ValueError(f"Token mismatch group={group_index} episode={index} field={column} "
                                 f"lengths={len(observed)}/{len(expected)} prefix_positions={mismatches[:20]}")
        if (episode["episode_sha256"] != original["sources"][index]["episode_sha256"]
            or episode["action_sha256"] != original["sources"][index]["action_sha256"]):
            raise ValueError("Raw token evidence binding changed")
    count = len(tokenize(row, recipe["drop_degenerate_groups"])["advantage"])
    if count != saved["retained_rows"] or count != original["retained_rows"]:
        raise ValueError("Stock preprocessing retained a different group")
    retained += count
if retained != audit["retained_rows"] or retained != recipe["gradient_accumulation_steps"]:
    raise ValueError("Accumulation no longer covers every retained row")
(run / "token-audit.json").write_text(json.dumps({"status": "passed", "sampled_episodes": 16,
    "tokenizer_sha256": fingerprint, "retained_rows": retained, "groups": 4, "mismatches": 0,
    "token_arrays_sha256": ledger["token_arrays_sha256"]}, indent=2) + "\n")
"""

VERIFY = r"""
import hashlib
import json
import math
from pathlib import Path
import sys
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model

run, snapshot = Path(sys.argv[1]), sys.argv[2]
checkpoints = run / "checkpoints"
if {path.name for path in checkpoints.glob("checkpoint-*")} != {"checkpoint-1", "checkpoint-2", "checkpoint-3"}:
    raise ValueError("Require exactly all three fixed checkpoints")
weights, states = {}, {}
for step in (1, 2, 3):
    folder = checkpoints / f"checkpoint-{step}"
    state = json.loads((folder / "trainer_state.json").read_text())
    values = load_file(folder / "adapter_model.safetensors")
    if state["global_step"] != step or not values or any(not torch.isfinite(value).all() for value in values.values()):
        raise ValueError("Missing/non-finite checkpoint or incomplete optimizer schedule")
    if not any("lora_B" in name and torch.count_nonzero(value) > 0 for name, value in values.items()):
        raise ValueError("Zero-initialized LoRA B did not change")
    weights[step], states[step] = values, state
state = states[3]
if state["max_steps"] != 3 or not math.isclose(state["epoch"], 3.0):
    raise ValueError("Stock training did not finish exactly three epochs/updates")
grads = [row for row in state["log_history"] if "grad_norm" in row]
if ([row["step"] for row in grads] != [1, 2, 3]
    or not all(math.isfinite(row["grad_norm"]) and row["grad_norm"] > 0 for row in grads)):
    raise ValueError("Need all three measured finite, nonzero gradient norms")
adapter = checkpoints / "checkpoint-3"
config = json.loads((adapter / "adapter_config.json").read_text())
if config["peft_type"] != "LORA" or config["init_lora_weights"] is not True:
    raise ValueError("Unexpected adapter initialization")
if weights[1].keys() != weights[3].keys():
    raise ValueError("Adapter inventory changed")
changed = [name for name in weights[1] if not torch.equal(weights[1][name], weights[3][name])]
if not changed:
    raise ValueError("No measured adapter change after first step")
inventory = {}
for path in sorted(checkpoints.rglob("*")):
    if path.is_symlink():
        raise ValueError("Checkpoint symlink")
    if path.is_file():
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        inventory[path.relative_to(checkpoints).as_posix()] = {"sha256": digest, "bytes": path.stat().st_size}
(run / "trainer-evidence.json").write_text(json.dumps({"trainer_state": state, "gradient_norms": grads,
    "changed_tensors_after_first_step": changed, "checkpoint_files": inventory}, indent=2) + "\n")
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise RuntimeError("Exactly one CUDA device is required")
configure_float32_matmul_precision()
tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
tokenizer.chat_template = (run / "inputs/qwen_action.jinja").read_text()
model = AutoModelForCausalLM.from_pretrained(snapshot, dtype=torch.bfloat16, device_map={"": 0},
    attn_implementation="sdpa", local_files_only=True, trust_remote_code=False)
finalize_loaded_model(model, weights_dir=snapshot)
model = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True).eval()
messages = [{"role": "system", "content": "Respond briefly."},
            {"role": "user", "content": "Write a bash command that prints hello."}]
ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
inputs = torch.tensor([ids], dtype=torch.long, device="cuda")
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    adapted = model(inputs, attention_mask=torch.ones_like(inputs), use_cache=False).logits[:, -1].float()
    with model.disable_adapter():
        base = model(inputs, attention_mask=torch.ones_like(inputs), use_cache=False).logits[:, -1].float()
if not torch.isfinite(adapted).all() or not torch.isfinite(base).all():
    raise ValueError("Reloaded model produced non-finite logits")
(run / "reload.json").write_text(json.dumps({"finite_logits": True, "prompt_ids": ids,
    "vocabulary_size": adapted.shape[-1], "adapter_vs_disabled_max_logit_difference": (adapted-base).abs().max().item()},
    indent=2) + "\n")
"""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def require_runtime_tmp_root():
    require(sys.platform.startswith("linux"), "Short socket paths require the Halo Linux image")
    root, temporary = Path("/"), Path("/tmp")
    root_info, info = root.lstat(), temporary.lstat()
    require(
        stat.S_ISDIR(root_info.st_mode)
        and root_info.st_uid == 0
        and not root_info.st_mode & 0o022
        and temporary == temporary.resolve()
        and stat.S_ISDIR(info.st_mode)
        and info.st_uid == 0
        and (not info.st_mode & 0o022 or info.st_mode & stat.S_ISVTX),
        "Require a canonical root-owned /tmp with sticky permissions when writable by others",
    )
    return temporary, info


def create_runtime_tmp():
    """Allocate a private short socket path independently of caller temporary-directory defaults."""
    temporary, parent = require_runtime_tmp_root()
    available = shutil.disk_usage(temporary).free
    require(type(available) is int and available >= 1024**3, "Need 1 GiB free on the actual short temp filesystem")
    path = Path(tempfile.mkdtemp(prefix="hr-", dir=temporary))
    info = path.lstat()
    require(
        path == path.resolve()
        and stat.S_ISDIR(info.st_mode)
        and info.st_uid == os.geteuid()
        and stat.S_IMODE(info.st_mode) == 0o700
        and len(os.fsencode(path)) <= 32,
        f"Short temporary directory identity or permissions are unsafe; retained at {path}",
    )
    return {
        "path": str(path),
        "uid": info.st_uid,
        "mode": stat.S_IMODE(info.st_mode),
        "device": info.st_dev,
        "inode": info.st_ino,
        "parent_device": parent.st_dev,
        "parent_inode": parent.st_ino,
        "encoded_bytes": len(os.fsencode(path)),
        "available_free_bytes": available,
        "minimum_free_bytes": 1024**3,
    }


def owned_children():
    # Reap exited children before checking for adopted descendants in separate sessions.
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if pid == 0:
            break
    rows = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            parts = (entry / "stat").read_text().rpartition(") ")[2].split()
            if int(parts[1]) == os.getpid():
                rows.append({"pid": int(entry.name), "state": parts[0], "process_group": int(parts[2])})
        except (FileNotFoundError, ProcessLookupError):
            pass
    return rows


def finish_runtime_tmp(record, *, verified):
    """Remove only an unchanged empty allocation after verified child cleanup; otherwise retain it."""
    result = {"allocation": record, "cleanup_verified": verified, "disposition": "retained"}
    if not verified:
        return {**result, "reason": "Run failed or descendant cleanup is unverified"}
    require(not owned_children(), "Adopted descendants remain; retain the temporary directory and stop")
    temporary, parent = require_runtime_tmp_root()
    path = Path(record["path"])
    info = path.lstat()
    require(
        path.parent == temporary
        and path == path.resolve()
        and stat.S_ISDIR(info.st_mode)
        and (parent.st_dev, parent.st_ino) == (record["parent_device"], record["parent_inode"])
        and (info.st_dev, info.st_ino, info.st_uid, stat.S_IMODE(info.st_mode))
        == (record["device"], record["inode"], record["uid"], 0o700)
        and info.st_uid == os.geteuid(),
        "Temporary directory identity changed; retain it and stop",
    )
    try:
        path.rmdir()
    except OSError as error:
        if error.errno not in (errno.ENOTEMPTY, errno.EEXIST):
            raise
        return {**result, "reason": "Directory is nonempty; recursive deletion is forbidden"}
    return {**result, "disposition": "removed", "reason": "Empty directory removed after verified child cleanup"}


def interrupted(number, frame):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise SystemExit(128 + number)


CLEANUP_TERM_SECONDS = 45
CLEANUP_KILL_SECONDS = 10


def adopt_descendants():
    if sys.platform.startswith("linux"):
        # Reap orphaned compiler/worker descendants instead of relying on the container's PID 1.
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
            number = ctypes.get_errno()
            raise OSError(number, os.strerror(number))


def group_exists(group):
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    return True


def wait_group(process, timeout):
    deadline = time.monotonic() + timeout
    while True:
        process.poll()  # Popen must reap its own leader before waitpid can reap adopted children.
        if process.returncode is not None:
            while True:
                try:
                    child, _ = os.waitpid(-process.pid, os.WNOHANG)
                except ChildProcessError:
                    break
                if child == 0:
                    break
        if not group_exists(process.pid):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(min(0.05, max(0, deadline - time.monotonic())))


def stop_group(process, record):
    if not wait_group(process, 0):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        if not wait_group(process, CLEANUP_TERM_SECONDS):
            record["forced_kill"] = True
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            if not wait_group(process, CLEANUP_KILL_SECONDS):
                raise RuntimeError("Child process group survived bounded SIGKILL/reaping; abort both runs")
    record["group_gone"] = True
    return record


@contextlib.contextmanager
def defer_signals(*, disarm_alarm):
    # Block only while swapping handlers. During Popen, managed signals must be unblocked so the
    # exec child inherits a normal mask; the parent's deferring handlers cannot interrupt ownership.
    managed = {signal.SIGALRM, signal.SIGTERM, signal.SIGINT}
    previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, managed)
    handlers = {number: signal.getsignal(number) for number in managed}
    started = time.monotonic()
    timer = signal.setitimer(signal.ITIMER_REAL, 0) if disarm_alarm else signal.getitimer(signal.ITIMER_REAL)
    state = {
        "signals": [],
        "timer_deadline": started + timer[0] if timer[0] else None,
        "timer_interval": timer[1],
        "elapsed": 0,
        "handlers": handlers,
    }

    def defer(number, frame):
        state["signals"].append(number)

    try:
        for number in managed:
            signal.signal(number, defer)
        signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask - managed)
        yield state
    finally:
        signal.pthread_sigmask(signal.SIG_BLOCK, managed)
        for number in signal.sigpending() & managed:
            state["signals"].append(signal.sigwait({number}))
        state["elapsed"] = time.monotonic() - started
        for number, handler in handlers.items():
            signal.signal(number, handler)
        signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)


def shield_cleanup():
    return defer_signals(disarm_alarm=True)


def propagate_startup_signals(state):
    for number in state["signals"]:
        handler = state["handlers"][number]
        if callable(handler):
            handler(number, None)
        elif handler != signal.SIG_IGN:
            raise SystemExit(128 + number)


def launch(command, run, phase, environment, timeout):
    require(timeout > 0, "Phase has no time remaining")
    adopt_descendants()
    started = time.monotonic()
    write(run / (phase + "-command.json"), {"command": command, "cwd": str(Path.cwd()), "timeout_seconds": timeout})
    with (run / (phase + ".log")).open("xb") as log:
        process = None
        failure = None
        cleanup_failure = None
        cleanup = {"process_group": None, "child_started": False, "group_gone": False, "forced_kill": False}
        try:
            with defer_signals(disarm_alarm=False) as startup:
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=environment,
                    start_new_session=True,
                )
                cleanup.update(process_group=process.pid, child_started=True)
            propagate_startup_signals(startup)
            code = process.wait(timeout=timeout)
            require(code == 0, phase + " failed; preserve evidence and stop")
        except BaseException as error:
            failure = error
        finally:
            with shield_cleanup() as signals:
                try:
                    if process is not None:
                        cleanup = stop_group(process, cleanup)
                    if cleanup["forced_kill"]:
                        write(run / "forced-kill.json", {"phase": phase, "abort_remaining_runs": True})
                        raise RuntimeError("Forced kill required; abort both-run validation")
                except BaseException as error:
                    cleanup_failure = error
                try:
                    write(
                        run / (phase + "-cleanup.json"),
                        {
                            **cleanup,
                            "deferred_signals": signals["signals"],
                            "alarm_disarmed": True,
                            "error": None
                            if cleanup_failure is None
                            else f"{type(cleanup_failure).__name__}: {cleanup_failure}",
                        },
                    )
                except BaseException as error:
                    if cleanup_failure is None:
                        cleanup_failure = error
    try:
        write(
            run / (phase + "-status.json"),
            {
                "exit_code": None if process is None else process.returncode,
                "elapsed_seconds": time.monotonic() - started,
                "failure": None if failure is None else f"{type(failure).__name__}: {failure}",
            },
        )
    except BaseException as error:
        if cleanup_failure is None:
            cleanup_failure = error
    if failure is not None:
        if cleanup_failure is not None:
            failure.add_note(f"Cleanup also failed: {type(cleanup_failure).__name__}: {cleanup_failure}")
        raise failure
    if cleanup_failure is not None:
        raise cleanup_failure
    for number in signals["signals"]:
        if number in (signal.SIGTERM, signal.SIGINT):
            raise SystemExit(128 + number)
    remaining = None if signals["timer_deadline"] is None else signals["timer_deadline"] - time.monotonic()
    if signal.SIGALRM in signals["signals"] or (remaining is not None and remaining <= 0):
        raise TimeoutError("Overall reproduction deadline expired during child cleanup")
    if remaining is not None:
        signal.setitimer(signal.ITIMER_REAL, remaining, signals["timer_interval"])


def phase_deadline(number, frame):
    raise TimeoutError("Stock reproduction work deadline reached; the remaining allocation is reserved for cleanup")


def main():
    command_started = time.monotonic()
    require(re.fullmatch(r"[0-9a-f]{40}", PUBLIC_REVISION), "Public dataset revision is still pending")
    require(
        all(re.fullmatch(r"[0-9a-f]{64}", value) for value in [*EXPECTED.values(), TOKEN_ARRAYS_SHA256]),
        "Measured input/token hashes are still pending",
    )
    # Leave bounded TERM/KILL/reap and report-writing time inside the 45-minute outer allocation.
    deadline = command_started + 2700 - CLEANUP_TERM_SECONDS - CLEANUP_KILL_SECONDS - 5
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGALRM, phase_deadline)
    signal.setitimer(signal.ITIMER_REAL, max(0.001, deadline - time.monotonic()))
    root = Path.cwd().resolve()
    require((root / "scripts/training/grpo/offline.py").is_file(), "Run from clean Halo checkout root")
    script = root / "scripts/training/grpo/offline.py"
    require(digest(script) == SCRIPT_SHA256, "Stock training script changed")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, timeout=20).strip()
    require(
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", BASE_COMMIT, commit],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
        ).returncode
        == 0,
        "Source must descend from the declared competition base",
    )
    require(
        not subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all"], text=True, timeout=20
        ).strip(),
        "Require a clean checkout",
    )
    scratch = Path(os.environ["RLVR_REPRO_SCRATCH"]).resolve(strict=True)
    require(scratch.is_dir() and not scratch.is_relative_to(root), "Use external scratch storage")
    require(shutil.disk_usage(scratch).free >= 70 * 1024**3, "Need 70 GiB free on the actual scratch volume")
    memory = {
        line.split(":", 1)[0]: int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith(("MemAvailable:", "MemTotal:"))
    }
    available = memory["MemAvailable"]
    cgroup = Path("/sys/fs/cgroup")
    if (cgroup / "memory.max").is_file():
        maximum = (cgroup / "memory.max").read_text().strip()
        if maximum != "max":
            available = min(available, int(maximum) - int((cgroup / "memory.current").read_text()))
    elif (cgroup / "memory/memory.limit_in_bytes").is_file():
        available = min(
            available,
            int((cgroup / "memory/memory.limit_in_bytes").read_text())
            - int((cgroup / "memory/memory.usage_in_bytes").read_text()),
        )
    require(available >= 64 * 1024**3, "Need 64 GiB available RAM within the cgroup limit")
    gpu = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"], text=True, timeout=20
        )
        .strip()
        .splitlines()
    )
    busy = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True, timeout=20
    ).strip()
    require(
        len(gpu) == 1 and "H200" in gpu[0] and float(gpu[0].split(",")[1]) >= 64 * 1024 and not busy,
        "Need one idle H200 with at least 64 GiB free",
    )
    os.umask(0o077)
    run = Path(tempfile.mkdtemp(prefix="halo-reproduce-" + commit[:8] + "-", dir=scratch))
    for name in ("home", "hf", "inputs", "datasets-cache"):
        (run / name).mkdir(mode=0o700)
    public_cache = scratch / "public-hub"
    public_cache.mkdir(mode=0o700, exist_ok=True)
    cache_entries = sorted(path.name for path in public_cache.iterdir())
    write(
        run / "public-cache.json",
        {
            "initial_state": "cold" if not cache_entries else "warm",
            "initial_top_level_entries": cache_entries,
            "anonymous_downloads": True,
        },
    )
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
        HOME=str(run / "home"),
        HF_HOME=str(run / "hf"),
        HF_HUB_CACHE=str(public_cache),
        HF_DATASETS_CACHE=str(run / "datasets-cache"),
        PYTHONPATH=str(root),
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CPATH="/usr/local/cuda/include:/usr/local/cuda/targets/x86_64-linux/include/cccl",
    )
    runtime_tmp = None
    temp_finished = False
    phase = "public-download"
    prefetch_started = time.monotonic()
    sys.stdout.write(json.dumps({"output": str(run), "source_revision": commit}) + "\n")
    sys.stdout.flush()
    try:
        with defer_signals(disarm_alarm=False) as startup:
            runtime_tmp = create_runtime_tmp()
            write(run / "runtime-temp.json", runtime_tmp)
        propagate_startup_signals(startup)
        environment["TMPDIR"] = runtime_tmp["path"]
        os.environ.clear()
        os.environ.update(environment)
        download_request = run / "download-request.json"
        write(
            download_request,
            {
                "repo": PUBLIC_REPO,
                "revision": PUBLIC_REVISION,
                "expected": EXPECTED,
                "model": MODEL,
                "model_revision": REVISION,
                "run": str(run),
                "cache_dir": str(public_cache),
            },
        )
        download_script = run / "download.py"
        download_script.write_text(DOWNLOAD)
        launch(
            [sys.executable, str(download_script), str(download_request)],
            run,
            phase,
            environment,
            deadline - time.monotonic(),
        )
        for name, expected in EXPECTED.items():
            require(digest(run / "inputs" / name) == expected, "Published input digest differs: " + name)
        downloaded = json.loads((run / "download-result.json").read_text())
        require(set(downloaded) == {"snapshot", "frozen"}, "Unexpected public-download result")
        snapshot = str(Path(downloaded["snapshot"]).resolve(strict=True))
        require(
            Path(snapshot).is_dir()
            and Path(snapshot).is_relative_to(public_cache.resolve())
            and Path(snapshot).name == REVISION,
            "Downloaded snapshot is not the pinned cached model",
        )
        write(
            run / "prefetch-status.json",
            {
                "elapsed_seconds": time.monotonic() - prefetch_started,
                "command_elapsed_seconds": time.monotonic() - command_started,
                "initial_cache_state": "cold" if not cache_entries else "warm",
            },
        )
        frozen = downloaded["frozen"]
        audit = json.loads((run / "inputs/validation.json").read_text())
        ledger = json.loads((run / "inputs/first-action-tokens.json").read_text())
        rows = [json.loads(line) for line in (run / "inputs/groups.jsonl").read_text().splitlines()]
        require(
            ledger["schema"] == 2
            and ledger["task_profile"] == TASK_PROFILE
            and ledger["plan_sha256"] == PLAN_SHA256
            and ledger["model"] == MODEL
            and ledger["revision"] == REVISION,
            "Wrong corrected study token ledger",
        )
        require(
            all(re.fullmatch(r"[0-9a-f]{40}", ledger[key]) for key in ("source_revision", "artifact_revision"))
            and re.fullmatch(r"[0-9a-f]{32}", ledger["reservation_id"])
            and re.fullmatch(r"[0-9a-f]{24}", ledger["job_id"])
            and all(
                re.fullmatch(r"[0-9a-f]{64}", ledger[key])
                for key in ("archive_record_sha256", "task_manifest_sha256", "pipeline_completed_sha256")
            ),
            "Corrected study provenance is incomplete",
        )
        require(
            [group["task_id"] for group in ledger["groups"]] == CORRECTED_TASKS
            and [group["group_index"] for group in ledger["groups"]] == [0, 1, 2, 3]
            and [[episode["seed"] for episode in group["episodes"]] for group in ledger["groups"]] == CORRECTED_SEEDS,
            "Incorrect task, group order, or generation seeds",
        )
        require(
            len(rows) == len(audit["groups"]) == len(ledger["groups"]) == 4
            and all(len(row["completions"]) == len(row["rewards"]) == 4 for row in rows)
            and all(len(group["episodes"]) == 4 for group in ledger["groups"]),
            "Incomplete 16-episode corpus",
        )
        require(
            audit["dataset_sha256"] == ledger["dataset_sha256"] == EXPECTED["groups.jsonl"]
            and ledger["validation_sha256"] == EXPECTED["validation.json"]
            and ledger["template_sha256"] == EXPECTED["qwen_action.jinja"],
            "Input binding changed",
        )
        material = [
            [
                {"prompt_ids": episode["prompt_ids"], "completion_ids": episode["completion_ids"]}
                for episode in group["episodes"]
            ]
            for group in ledger["groups"]
        ]
        observed = hashlib.sha256(json.dumps(material, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        require(observed == ledger["token_arrays_sha256"] == TOKEN_ARRAYS_SHA256, "Sampled token arrays changed")
        required = {
            "model_name_or_path": MODEL,
            "model_revision": REVISION,
            "num_train_epochs": 3.0,
            "max_prompt_length": 8192,
            "max_completion_length": 4096,
            "loss_type": "grpo",
            "advantage_method": "z_norm",
            "drop_degenerate_groups": True,
            "policy_gradient_formulation": "reinforce",
            "kl_beta": 0.02,
            "min_log_prob": None,
            "use_peft": True,
            "bf16": True,
            "attn_implementation": "sdpa",
            "force_chat_template": True,
            "lora_r": 8,
            "lora_target_modules": ["q_proj", "v_proj"],
            "per_device_train_batch_size": 1,
            "seed": 42,
            "data_seed": 42,
            "report_to": "none",
        }
        require(all(frozen.get(key) == value for key, value in required.items()), "Frozen training recipe changed")
        require(
            audit["retained_rows"] in (4, 8, 12, 16)
            and frozen["gradient_accumulation_steps"] == audit["retained_rows"]
            and not frozen.get("push_to_hub", False)
            and not frozen.get("resume_from_checkpoint", False)
            and frozen.get("max_steps", -1) == -1,
            "Wrong schedule, accumulation, or reporting contract",
        )
        relocated = {
            **frozen,
            "dataset": [str(run / "inputs/groups.jsonl")],
            "chat_template": str(run / "inputs/qwen_action.jinja"),
            "output_dir": str(run / "checkpoints"),
        }
        with (run / "training.yaml").open("x") as stream:
            # JSON is a YAML subset accepted by Halo; only the three validated path values change.
            json.dump(relocated, stream, indent=2, allow_nan=False)
            stream.write("\n")
        write(
            run / "inputs.json",
            {
                "source_revision": commit,
                "public_repo": PUBLIC_REPO,
                "public_revision": PUBLIC_REVISION,
                "files_sha256": EXPECTED,
                "stock_script_sha256": SCRIPT_SHA256,
                "training_plan_sha256": PLAN_SHA256,
                "task_profile": TASK_PROFILE,
                "training_source_revision": ledger["source_revision"],
                "training_artifact_revision": ledger["artifact_revision"],
                "training_reservation_id": ledger["reservation_id"],
                "training_job_id": ledger["job_id"],
                "token_arrays_sha256": observed,
                "python": sys.version,
                "gpu": gpu,
                "available_memory_bytes": available,
                "installed_versions": {
                    name: metadata.version(name)
                    for name in (
                        "torch",
                        "transformers",
                        "peft",
                        "datasets",
                        "accelerate",
                        "huggingface-hub",
                        "ruamel.yaml",
                    )
                },
                "relocations": {
                    name: {"original": frozen[name], "local": relocated[name]}
                    for name in ("dataset", "chat_template", "output_dir")
                },
                "resolved_recipe_sha256": digest(run / "training.yaml"),
            },
        )
        environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        phase = "token-audit"
        audit_script = run / "audit.py"
        audit_script.write_text(AUDIT)
        launch(
            [sys.executable, str(audit_script), str(run), snapshot],
            run,
            phase,
            environment,
            min(300, deadline - time.monotonic()),
        )
        phase = "stock-training"
        command = [sys.executable, str(script), str(run / "training.yaml"), "--report_to=none"]
        launch(command, run, phase, environment, min(2400, deadline - time.monotonic() - 180))
        phase = "checkpoint-and-reload"
        verify_script = run / "verify.py"
        verify_script.write_text(VERIFY)
        launch(
            [sys.executable, str(verify_script), str(run), snapshot],
            run,
            phase,
            environment,
            deadline - time.monotonic(),
        )
        with defer_signals(disarm_alarm=False) as finalization:
            write(run / "runtime-temp-cleanup.json", finish_runtime_tmp(runtime_tmp, verified=True))
            temp_finished = True
        propagate_startup_signals(finalization)
        write(
            run / "completed.json",
            {
                "status": "complete",
                "source_revision": commit,
                "updates": 3,
                "retained_rows": audit["retained_rows"],
                "selected_adapter": str(run / "checkpoints/checkpoint-3"),
                "evidence_sha256": {
                    name: digest(run / name)
                    for name in (
                        "inputs.json",
                        "public-cache.json",
                        "prefetch-status.json",
                        "token-audit.json",
                        "trainer-evidence.json",
                        "reload.json",
                        "runtime-temp.json",
                        "runtime-temp-cleanup.json",
                    )
                },
                "elapsed_seconds": time.monotonic() - command_started,
                "task_evaluation_performed": False,
            },
        )
    except BaseException as error:
        if runtime_tmp is not None and not temp_finished:
            try:
                with shield_cleanup():
                    write(run / "runtime-temp-cleanup.json", finish_runtime_tmp(runtime_tmp, verified=False))
            except BaseException as receipt_error:
                error.add_note(f"Temporary-directory retention receipt failed: {receipt_error}")
        write(
            run / "incomplete.json",
            {
                "status": "incomplete",
                "phase": phase,
                "error": f"{type(error).__name__}: {error}",
                "abort_remaining_runs": True,
            },
        )
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    main()
