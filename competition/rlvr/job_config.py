"""Private pipeline configurations and preflight for bootstrap-owned job paths."""

import argparse
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODES = ("training", "eval", "training-scaffolded", "eval-scaffolded", "training-corrected", "eval-corrected")
TRAINING_PLANS = {
    "training-scaffolded": "training_plan_scaffolded.json",
    "training-corrected": "training_plan_corrected.json",
}
EVAL_SELECTIONS = {
    "eval-scaffolded": "eval_training_selection.json",
    "eval-corrected": "eval_training_selection_corrected.json",
}


def _private_directory(path):
    if not path.is_absolute() or path != path.resolve():
        raise ValueError("Job directories must be canonical absolute paths")
    info = path.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != 0 or stat.S_IMODE(info.st_mode) != 0o700:
        raise ValueError("Job directories must be private root-owned directories")
    return path


def _read_config(path):
    if not path.is_absolute() or path != path.resolve():
        raise ValueError("Job configuration paths must be canonical and absolute")
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as source:
        info = os.fstat(source.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != 0
            or info.st_nlink != 1
            or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_size > 128 * 1024
        ):
            raise ValueError("Job configuration must be one bounded private root-owned file")
        content = source.read(128 * 1024 + 1)
        if len(content) != info.st_size:
            raise ValueError("Job configuration changed while reading")
    return json.loads(content)


def prepare_config(mode, explicit=None):
    """Return an explicit config unchanged, or create one from private HF bootstrap directories."""
    if mode not in MODES or os.geteuid() != 0:
        raise ValueError("The training and eval job entry points require the root Halo image")
    if explicit is not None:
        path = Path(explicit)
        config = _read_config(path)
        if mode in TRAINING_PLANS and config.get("plan") != str(ROOT / "competition/rlvr" / TRAINING_PLANS[mode]):
            raise ValueError("The scaffolded training entry point requires its canonical separate plan")
        if mode in EVAL_SELECTIONS and (
            config.get("plan") != str(ROOT / "competition/rlvr/eval_plan.json")
            or config.get("training_selection") != str(ROOT / "competition/rlvr" / EVAL_SELECTIONS[mode])
        ):
            raise ValueError("Scaffolded evaluation requires the original eval plan and explicit training selection")
        return path, config
    output = _private_directory(Path(os.environ["RLVR_OUTPUT_DIR"]))
    launch = output / "launch.json"
    _read_config(launch)
    home = Path(os.environ["HF_HOME"])
    if not home.is_absolute() or home != home.resolve():
        raise ValueError("HF_HOME must be a canonical absolute private directory")
    _private_directory(home.parent)
    if not home.exists():
        home.mkdir(mode=0o700)
    _private_directory(home)
    pipeline = mode.split("-", 1)[0]
    config = {
        "schema": 1,
        "plan": str(ROOT / "competition/rlvr" / f"{pipeline}_plan.json"),
        "cache_dir": str(home / "hub"),
        "output_directory": str(output / f"{mode}-pilot"),
        "launch_record": str(launch),
    }
    if mode in TRAINING_PLANS:
        config.update(
            plan=str(ROOT / "competition/rlvr" / TRAINING_PLANS[mode]),
            output_directory=str(output / ("corrected-pilot" if mode == "training-corrected" else "scaffolded-pilot")),
        )
    if pipeline == "eval":
        config.update(
            input_record=str(output / "inputs.json"),
            runtime_directory=str(home.parent / "evaluation-runtime"),
            public_python_target="/tmp/halo-public-opencv",
        )
    if mode in EVAL_SELECTIONS:
        config.update(
            training_selection=str(ROOT / "competition/rlvr" / EVAL_SELECTIONS[mode]),
            output_directory=str(output / mode),
        )
    path = output / f"{mode}-config.json"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "w") as destination:
        os.fchmod(destination.fileno(), 0o600)
        json.dump(config, destination, indent=2, allow_nan=False)
        destination.write("\n")
    return path, config


def run(mode, explicit=None):
    path, config = prepare_config(mode, explicit)
    scratch = Path(config["cache_dir"]).parent
    if not scratch.exists():
        _private_directory(scratch.parent)
        scratch.mkdir(mode=0o700)
    _private_directory(scratch)
    output = _private_directory(Path(config["launch_record"]).parent)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "competition.rlvr.runtime_probe",
            "--scratch",
            str(scratch),
            "--output",
            str(output / "runtime-probe.json"),
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        ["uv", "--no-config", "pip", "install", "--system", "--no-deps", "mini-swe-agent==2.4.6"],
        cwd=ROOT,
        check=True,
    )
    os.chdir(ROOT)
    pipeline = mode.split("-", 1)[0]
    os.execv(sys.executable, [sys.executable, "-m", f"competition.rlvr.{pipeline}_pipeline", "--config", str(path)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("config", type=Path, nargs="?", help="Optional existing private absolute configuration")
    args = parser.parse_args()
    run(args.mode, args.config)


if __name__ == "__main__":
    main()
