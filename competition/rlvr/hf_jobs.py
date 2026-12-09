"""Private source staging, conservative cost reservations, and one-GPU HF Jobs."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from huggingface_hub import HfApi, get_token

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from competition.rlvr.job_inputs import verify_remote_inputs  # noqa: E402

TERMINAL_STAGES = frozenset({"COMPLETED", "ERROR", "CANCELED", "DELETED"})
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

# The parent retains the credential; the training subprocess receives no Hub secret.
BOOTSTRAP = r"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tarfile
import threading
import time
from huggingface_hub import HfApi, hf_hub_download

spec = json.loads(sys.argv[1])
os.umask(0o077)
token = os.environ.pop("HF_TOKEN")
os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
api = HfApi(token=token)
if api.whoami()["name"] != "codecodes123":
    raise RuntimeError("Job credential belongs to the wrong account")
if not api.dataset_info(spec["repo"]).private:
    raise RuntimeError("Artifact repository must remain private")
scratch = Path(spec["scratch"])
scratch.mkdir(parents=True, mode=0o700, exist_ok=True)
if scratch.is_symlink() or scratch.stat().st_uid != os.geteuid() or stat.S_IMODE(scratch.stat().st_mode) != 0o700:
    raise RuntimeError("Job scratch must be one private directory owned by the supervisor")
if shutil.disk_usage(scratch).free < 50 * 1024**3:
    raise RuntimeError("Scratch needs at least 50 GiB free before staging")
os.environ["HF_HOME"] = str(scratch / "hf")
archive = Path(hf_hub_download(spec["repo"], spec["archive"], repo_type="dataset",
    revision=spec["staging_revision"], token=token, local_dir=scratch / "source-download"))
if hashlib.sha256(archive.read_bytes()).hexdigest() != spec["sha256"]:
    raise RuntimeError("Source archive digest differs from the launch record")
source = scratch / "source" / spec["source_revision"]
source.mkdir(parents=True, exist_ok=False)
with tarfile.open(archive) as bundle:
    bundle.extractall(source, filter="data")
sys.path.insert(0, str(source))
origin = Path(importlib.util.find_spec("halo").origin).resolve()
if not origin.is_relative_to(source.resolve()):
    raise RuntimeError("Halo import resolved outside the staged checkout")
outputs = scratch / "outputs" / spec["reservation_id"]
outputs.mkdir(parents=True, exist_ok=False)
env = dict(os.environ, PYTHONPATH=str(source), RLVR_OUTPUT_DIR=str(outputs),
    HF_DATASETS_CACHE=str(scratch / "datasets"), TMPDIR=str(scratch / "tmp"))
Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
manifest = {key: value for key, value in spec.items() if key != "command"}
manifest["command"] = spec["command"]
manifest["halo_source"] = str(origin)
(outputs / "launch.json").write_text(json.dumps(manifest, indent=2) + "\n")
stop = threading.Event()
upload_errors = []
def persist():
    api.upload_folder(repo_id=spec["repo"], repo_type="dataset", folder_path=outputs,
        path_in_repo="runs/" + spec["reservation_id"],
        ignore_patterns=["*.lock", "*.tmp", ".env", "**/.env", "**/token", ".cache/**", "**/.cache/**"],
        commit_message="Persist private Halo run artifacts")
def upload_error_message(error):
    return json.dumps({"type": type(error).__name__,
        "message": str(error).replace(token, "[REDACTED_HF_TOKEN]")[:512]})
def periodic_upload():
    while not stop.wait(60):
        try:
            persist()
        except Exception as error:
            upload_errors.append(type(error).__name__)
            print("Artifact upload retry needed:", upload_error_message(error), flush=True)
sync = threading.Thread(target=periodic_upload, daemon=True)
sync.start()
print(json.dumps({"source_revision": spec["source_revision"], "halo_source": str(origin),
    "outputs": str(outputs)}), flush=True)
status = 1
try:
    if spec.get("inputs") is not None:
        from competition.rlvr.job_inputs import stage_inputs
        stage_inputs(api, token, spec["inputs"], scratch / "inputs" / spec["reservation_id"], outputs, spec["repo"])
    with (outputs / "console.log").open("w") as log:
        child = subprocess.Popen(spec["command"], cwd=source, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in child.stdout:
            line = line.replace(token, "[REDACTED_HF_TOKEN]")
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        status = child.wait()
finally:
    stop.set()
    sync.join()
    (outputs / "completion.json").write_text(json.dumps({"exit_code": status,
        "completed_at_unix": time.time(), "periodic_upload_errors": upload_errors}) + "\n")
    try:
        persist()
    except Exception as error:
        raise RuntimeError("Final artifact upload failed: " + upload_error_message(error)) from None
raise SystemExit(status)
"""


def validate_account(name):
    """Reject any account outside the participant's compute authorization."""
    if name != "codecodes123":
        raise ValueError("Only the codecodes123 account is authorized")


def validate_ledger(ledger):
    """Reject a ledger that broadens the recorded authorization; do not normalize it."""
    validate_account(ledger["account"])
    if (
        ledger["schema"] != 1
        or ledger["total_limit_micro_usd"] != 75_000_000
        or ledger["compute_limit_micro_usd"] != 70_000_000
        or ledger["reserve_micro_usd"] != 5_000_000
        or ledger["startup_allowance_minutes"] != 0
        or ledger["flavor"] != "h200"
        or ledger["image"] != IMAGE
        or not ledger["artifact_repo"].startswith("codecodes123/")
    ):
        raise ValueError("Ledger differs from the authorized account, image, GPU, or budget")
    ids = [entry["reservation_id"] for entry in ledger["jobs"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate budget reservation IDs")
    for entry in ledger["jobs"]:
        if not isinstance(entry["reserved_micro_usd"], int) or entry["reserved_micro_usd"] <= 0:
            raise ValueError("Every reservation must retain a positive integer cost")
        charged = entry.get("charged_upper_bound_micro_usd")
        if charged is not None and (type(charged) is not int or charged <= 0):
            raise ValueError("A terminal cost upper bound must be a positive integer")
        if charged is not None and entry["stage"] not in TERMINAL_STAGES:
            raise ValueError("A nonterminal job must keep its full cost reservation")


def reserve_cost(ledger, hardware, minutes, active_jobs):
    """Reserve a full HF attempt, including image pull and mounts, or raise before spending."""
    validate_ledger(ledger)
    if not isinstance(minutes, int) or isinstance(minutes, bool) or minutes <= 0:
        raise ValueError("Timeout must be a positive whole number of minutes")
    if active_jobs or any(entry.get("stage") not in TERMINAL_STAGES for entry in ledger["jobs"]):
        raise ValueError("An active or unresolved job prevents another launch")
    accelerator = hardware.accelerator
    if (
        hardware.name != "h200"
        or accelerator is None
        or accelerator.type != "gpu"
        or accelerator.model != "H200"
        or str(accelerator.quantity) != "1"
        or hardware.unit_label != "minute"
    ):
        raise ValueError("Only one H200 with minute-based pricing is authorized")
    rate = hardware.unit_cost_micro_usd
    if not isinstance(rate, int) or rate <= 0:
        raise ValueError("Hardware price must be a positive integer in micro-USD")
    reserved = minutes * rate
    previous = sum(entry.get("charged_upper_bound_micro_usd", entry["reserved_micro_usd"]) for entry in ledger["jobs"])
    if previous + reserved > ledger["compute_limit_micro_usd"]:
        raise ValueError("The full attempt timeout exceeds the remaining USD 70 compute budget")
    return reserved


def save_ledger(path, ledger):
    """Atomically replace the ledger after flushing the new reservation to disk."""
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        json.dump(ledger, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


@contextmanager
def locked_ledger(path):
    with path.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = json.loads(path.read_text())
        validate_ledger(ledger)
        yield ledger


def build_api():
    """Use only the isolated SDK credential, refusing environment token overrides."""
    expected = Path.home() / ".cache" / "huggingface-halo-codecodes123"
    if Path(os.environ.get("HF_HOME", "")).expanduser().resolve() != expected.resolve():
        raise ValueError("Set HF_HOME to the isolated huggingface-halo-codecodes123 credential directory")
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        raise ValueError("Unset HF_TOKEN and HUGGING_FACE_HUB_TOKEN before using the launcher")
    token = get_token()
    if not token:
        raise ValueError("The isolated SDK credential is missing")
    api = HfApi(token=token)
    validate_account(api.whoami()["name"])
    return api, token


def refresh_jobs(api, ledger):
    """Record terminal wall-clock upper bounds; these are not measured billing charges."""
    jobs = api.list_jobs(namespace=ledger["account"])
    by_id = {job.id: job for job in jobs}
    by_reservation = {(job.labels or {}).get("reservation"): job for job in jobs}
    for entry in ledger["jobs"]:
        job = by_id.get(entry.get("job_id")) or by_reservation.get(entry["reservation_id"])
        if job is not None:
            entry.update(job_id=job.id, stage=job.status.stage, observed_at=datetime.now(UTC).isoformat())
            if job.created_at is not None:
                entry["provider_created_at"] = job.created_at.isoformat()
            if job.status.stage in TERMINAL_STAGES and "charged_upper_bound_micro_usd" not in entry:
                elapsed = max(1, time.time() - entry["submitted_at_unix"])
                entry["observed_wall_minutes_upper_bound"] = math.ceil(elapsed / 60)
                entry["charged_upper_bound_micro_usd"] = (
                    entry["observed_wall_minutes_upper_bound"] * entry["rate_micro_usd_per_minute"]
                )
    tracked = {entry.get("job_id") for entry in ledger["jobs"]}
    return [job for job in jobs if job.status.stage not in TERMINAL_STAGES or job.id not in tracked]


def stage_source(api, root, revision, repo_id):
    """Upload exactly one committed source snapshot to an explicitly private dataset."""
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Pass a full 40-character committed source revision")
    resolved = subprocess.check_output(["git", "rev-parse", f"{revision}^{{commit}}"], cwd=root, text=True).strip()
    if resolved != revision:
        raise ValueError("Source revision did not resolve to the requested commit")
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    if not api.dataset_info(repo_id).private:
        raise ValueError("Refusing to stage private code into a public dataset")
    with tempfile.TemporaryDirectory(prefix="halo-stage-") as temporary:
        archive = Path(temporary) / "source.tar.gz"
        subprocess.run(["git", "archive", "--format=tar.gz", f"--output={archive}", revision], cwd=root, check=True)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        path = f"sources/{revision}.tar.gz"
        commit = api.upload_file(
            path_or_fileobj=archive,
            path_in_repo=path,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Stage Halo source {revision}",
        )
    return {"archive": path, "sha256": digest, "staging_revision": commit.oid}


def monitor(api, ledger_path, reservation_id):
    """Keep an absolute wall-clock cancellation deadline, including Starting time."""
    while True:
        with locked_ledger(ledger_path) as ledger:
            refresh_jobs(api, ledger)
            entry = next(item for item in ledger["jobs"] if item["reservation_id"] == reservation_id)
            save_ledger(ledger_path, ledger)
            sys.stdout.write(
                json.dumps(
                    {
                        "job_id": entry.get("job_id"),
                        "stage": entry["stage"],
                        "reserved_usd": entry["reserved_micro_usd"] / 1_000_000,
                    }
                )
                + "\n"
            )
            sys.stdout.flush()
            if entry["stage"] in TERMINAL_STAGES:
                return entry
            if time.time() >= entry["cancel_at_unix"]:
                if not entry.get("job_id"):
                    raise RuntimeError("Submission remains ambiguous; reconcile it before any further launch")
                api.cancel_job(job_id=entry["job_id"], namespace=ledger["account"])
        time.sleep(15)


def encode_launch_spec(spec):
    """Bound the single Linux argv entry before recording a paid reservation."""
    encoded = json.dumps(spec, allow_nan=False)
    if len(encoded.encode()) > 96 * 1024:
        raise ValueError("Launch specification exceeds the bounded bootstrap argument size")
    return encoded


def launch(args, api, token):
    root = Path(__file__).resolve().parents[2]
    with locked_ledger(args.ledger) as ledger:
        active = refresh_jobs(api, ledger)
        save_ledger(args.ledger, ledger)
        hardware = next(item for item in api.list_jobs_hardware() if item.name == ledger["flavor"])
        reserve_cost(ledger, hardware, args.minutes, active)
        command = args.command or ["python", "competition/rlvr/runtime_probe.py"]
        if command[0] == "--":
            command = command[1:]
        if not command or command[0] not in {"python", "bash"}:
            raise ValueError("Run a source entry point through python or bash, never the image's halo executable")
        inputs = json.loads(args.inputs.read_text()) if args.inputs is not None else None
        if inputs is not None:
            verify_remote_inputs(api, inputs, ledger["artifact_repo"])
        staged = stage_source(api, root, args.revision, ledger["artifact_repo"])
        validate_account(api.whoami()["name"])
        active = refresh_jobs(api, ledger)
        hardware = next(item for item in api.list_jobs_hardware() if item.name == ledger["flavor"])
        cost = reserve_cost(ledger, hardware, args.minutes, active)
        submitted = time.time()
        entry = {
            "reservation_id": uuid.uuid4().hex,
            "source_revision": args.revision,
            "reserved_micro_usd": cost,
            "rate_micro_usd_per_minute": hardware.unit_cost_micro_usd,
            "timeout_minutes": args.minutes,
            "startup_allowance_minutes": ledger["startup_allowance_minutes"],
            "submitted_at_unix": submitted,
            "stage": "SUBMITTING",
            "cancel_at_unix": submitted + args.minutes * 60,
        }
        spec = dict(
            staged,
            source_revision=args.revision,
            reservation_id=entry["reservation_id"],
            cancel_at_unix=entry["cancel_at_unix"],
            scratch=args.scratch,
            command=command,
            inputs=inputs,
            repo=ledger["artifact_repo"],
        )
        encoded = encode_launch_spec(spec)
        ledger["jobs"].append(entry)
        save_ledger(args.ledger, ledger)
        try:
            job = api.run_job(
                image=ledger["image"],
                command=["python", "-u", "-c", BOOTSTRAP, encoded],
                flavor=ledger["flavor"],
                timeout=args.minutes * 60,
                namespace=ledger["account"],
                labels={"project": "halo-rlvr", "reservation": entry["reservation_id"], "source": args.revision},
                env={"PYTHONUNBUFFERED": "1"},
                secrets={"HF_TOKEN": token},
            )
        except BaseException:
            entry["stage"] = "SUBMISSION_UNKNOWN"
            save_ledger(args.ledger, ledger)
            raise
        entry.update(job_id=job.id, stage=job.status.stage, url=job.url)
        save_ledger(args.ledger, ledger)
        sys.stdout.write(
            json.dumps({"job_id": job.id, "url": job.url, "reservation_id": entry["reservation_id"]}) + "\n"
        )
        sys.stdout.flush()
    try:
        return monitor(api, args.ledger, entry["reservation_id"])
    except BaseException:
        api.cancel_job(job_id=job.id, namespace=ledger["account"])
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=Path(__file__).with_name("budget.json"))
    subparsers = parser.add_subparsers(dest="action", required=True)
    submit = subparsers.add_parser("launch", help="Stage private source, reserve the budget, launch, and monitor")
    submit.add_argument("--revision", required=True)
    submit.add_argument("--minutes", required=True, type=int)
    submit.add_argument("--scratch", default="/tmp/halo-rlvr")
    submit.add_argument("--inputs", type=Path, help="Exact private artifact files, digests and immutable revision")
    submit.add_argument("command", nargs=argparse.REMAINDER)
    subparsers.add_parser("status", help="Read provider state and update observations without launching")
    watch = subparsers.add_parser("monitor", help="Resume the cancellation guard for an existing reservation")
    watch.add_argument("reservation_id")
    args = parser.parse_args()
    api, token = build_api()
    if args.action == "launch":
        return 0 if launch(args, api, token)["stage"] == "COMPLETED" else 1
    elif args.action == "monitor":
        return 0 if monitor(api, args.ledger, args.reservation_id)["stage"] == "COMPLETED" else 1
    else:
        with locked_ledger(args.ledger) as ledger:
            refresh_jobs(api, ledger)
            save_ledger(args.ledger, ledger)
            sys.stdout.write(json.dumps(ledger, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
