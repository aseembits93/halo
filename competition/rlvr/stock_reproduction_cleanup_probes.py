"""Bounded stdlib lifecycle probes only; never call stock reproduction main, Halo, or Torch."""

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import platform
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

CHILD = """
import json, os, signal, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path(sys.argv[1]).write_text(json.dumps({'pid': os.getpid(), 'pgid': os.getpgrp()}))
time.sleep(60)
"""

LEADER = """
import json, os, subprocess, sys, time
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({'pid': os.getpid(), 'pgid': os.getpgrp()}))
subprocess.Popen([sys.executable, '-c', sys.argv[3], sys.argv[2]])
deadline = time.monotonic() + 3
while not Path(sys.argv[2]).exists():
    if time.monotonic() >= deadline:
        raise TimeoutError('Fixture descendant did not start')
    time.sleep(0.01)
"""

STARTUP_CHILD = """
import json, os, signal, sys, time
from pathlib import Path
managed = {signal.SIGALRM, signal.SIGTERM, signal.SIGINT}
blocked = signal.pthread_sigmask(signal.SIG_BLOCK, set())
Path(sys.argv[1]).write_text(json.dumps({'pid': os.getpid(), 'pgid': os.getpgrp(),
                                      'blocked_managed_signals': sorted(blocked & managed)}))
time.sleep(2)
"""


def write(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n")


def single_case(draft, output, name):
    spec = importlib.util.spec_from_file_location("stock_reproduction_draft", draft)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.CLEANUP_TERM_SECONDS = 0.65
    module.CLEANUP_KILL_SECONDS = 3
    signal.signal(signal.SIGALRM, module.phase_deadline)
    signal.signal(signal.SIGTERM, module.interrupted)
    signal.signal(signal.SIGINT, module.interrupted)
    environment = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONDONTWRITEBYTECODE": "1"}
    timer = None
    observed = None
    started = time.monotonic()
    try:
        if name == "alarm-during-timeout-cleanup":
            command = [sys.executable, "-c", CHILD, str(output / "child.json")]

            def inject_alarm():
                deadline = time.monotonic() + 2
                while not (output / "child.json").exists():
                    if time.monotonic() >= deadline:
                        return
                    time.sleep(0.005)
                time.sleep(0.25)
                os.kill(os.getpid(), signal.SIGALRM)

            timer = threading.Thread(target=inject_alarm)
            timer.start()
            signal.setitimer(signal.ITIMER_REAL, 0.4)
            try:
                module.launch(command, output, "fixture", environment, 0.15)
            except subprocess.TimeoutExpired as error:
                observed = {"type": type(error).__name__, "notes": getattr(error, "__notes__", [])}
            else:
                raise AssertionError("Original phase timeout was not preserved")
            timer.join(timeout=3)
            assert not timer.is_alive()
            cleanup = json.loads((output / "fixture-cleanup.json").read_text())
            assert signal.SIGALRM in cleanup["deferred_signals"], cleanup
            assert cleanup["forced_kill"] and cleanup["group_gone"], cleanup
            assert signal.getitimer(signal.ITIMER_REAL)[0] == 0
        elif name == "leader-exit-with-lingering-descendant":
            command = [sys.executable, "-c", LEADER, str(output / "leader.json"), str(output / "child.json"), CHILD]
            try:
                module.launch(command, output, "fixture", environment, 3)
            except RuntimeError as error:
                assert str(error) == "Forced kill required; abort both-run validation", error
                observed = {"type": type(error).__name__, "message": str(error)}
            else:
                raise AssertionError("A forced-kill descendant must abort the pair")
            cleanup = json.loads((output / "fixture-cleanup.json").read_text())
            assert cleanup["forced_kill"] and cleanup["group_gone"], cleanup
            status = json.loads((output / "fixture-status.json").read_text())
            assert status["exit_code"] == 0, status
        elif name == "normal-exit-retains-deadline":
            signal.setitimer(signal.ITIMER_REAL, 3)
            module.launch([sys.executable, "-c", "pass"], output, "fixture", environment, 2)
            remaining = signal.getitimer(signal.ITIMER_REAL)[0]
            assert 0 < remaining < 3, remaining
            cleanup = json.loads((output / "fixture-cleanup.json").read_text())
            assert not cleanup["forced_kill"] and cleanup["group_gone"], cleanup
            observed = {"remaining_alarm_seconds": remaining}
        elif name == "signal-during-process-startup":
            observed = []
            for number, expected in ((signal.SIGALRM, TimeoutError), (signal.SIGTERM, SystemExit)):
                signal.signal(signal.SIGTERM, module.interrupted)
                case = output / signal.Signals(number).name
                case.mkdir(mode=0o700)
                original = subprocess.Popen
                created = []

                def interrupted_popen(*args, original=original, created=created, case=case, number=number, **kwargs):
                    child = original(*args, **kwargs)
                    created.append(child)
                    deadline = time.monotonic() + 3
                    while not (case / "child.json").exists():
                        if time.monotonic() >= deadline:
                            raise AssertionError("Startup fixture never reported its signal mask")
                        time.sleep(0.005)
                    os.kill(os.getpid(), number)
                    return child

                try:
                    subprocess.Popen = interrupted_popen
                    try:
                        module.launch(
                            [sys.executable, "-c", STARTUP_CHILD, str(case / "child.json")],
                            case,
                            "fixture",
                            environment,
                            3,
                        )
                    except (TimeoutError, SystemExit) as error:
                        assert isinstance(error, expected), type(error).__name__
                        actual = type(error).__name__
                    else:
                        raise AssertionError("The deferred startup signal was not propagated")
                    cleanup = json.loads((case / "fixture-cleanup.json").read_text())
                    child_record = json.loads((case / "child.json").read_text())
                    assert child_record["blocked_managed_signals"] == [], child_record
                    assert cleanup["child_started"] and cleanup["group_gone"], cleanup
                    assert not module.group_exists(cleanup["process_group"]), cleanup
                    observed.append(
                        {
                            "signal": signal.Signals(number).name,
                            "original_error": actual,
                            "child_managed_mask_clear": True,
                            "group_gone": True,
                        }
                    )
                finally:
                    subprocess.Popen = original
                    for child in created:
                        with contextlib.suppress(ProcessLookupError):
                            os.killpg(child.pid, signal.SIGKILL)
                        child.wait(timeout=3)
                        assert not module.group_exists(child.pid)
        else:
            raise ValueError(name)
        assert not module.group_exists(cleanup["process_group"]), cleanup
        heavy = sorted(name for name in sys.modules if name == "torch" or name == "halo" or name.startswith("halo."))
        assert not heavy, heavy
        write(
            output / "result.json",
            {
                "case": name,
                "passed": True,
                "observed": observed,
                "group_gone": True,
                "elapsed_seconds": time.monotonic() - started,
                "platform": platform.platform(),
                "linux_subreaper_exercised": sys.platform.startswith("linux"),
                "halo_or_torch_modules": heavy,
            },
        )
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if timer is not None:
            timer.join(timeout=3)


def emergency_cleanup(output):
    # Only signal fixture groups whose exact IDs the trusted probe wrote itself.
    for path in output.rglob("*.json"):
        if path.name not in ("child.json", "leader.json", "fixture-cleanup.json"):
            continue
        data = json.loads(path.read_text())
        group = data.get("pgid", data.get("process_group"))
        if isinstance(group, int) and group > 1 and group != os.getpgrp():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(group, signal.SIGKILL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case")
    args = parser.parse_args()
    if args.case:
        single_case(args.draft, args.output, args.case)
        return
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    reports = []
    for name in (
        "alarm-during-timeout-cleanup",
        "leader-exit-with-lingering-descendant",
        "normal-exit-retains-deadline",
        "signal-during-process-startup",
    ):
        output = args.output / name
        output.mkdir(mode=0o700)
        with (output / "supervisor.log").open("w") as log:
            process = subprocess.Popen(
                [sys.executable, "-B", __file__, "--draft", str(args.draft), "--output", str(output), "--case", name],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=3)
                emergency_cleanup(output)
                raise
        if code != 0:
            emergency_cleanup(output)
            raise RuntimeError(f"Probe {name} failed: {output / 'supervisor.log'}")
        reports.append(json.loads((output / "result.json").read_text()))
    record = {
        "passed": True,
        "cases": reports,
        "draft_sha256": hashlib.sha256(args.draft.read_bytes()).hexdigest(),
        "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "linux_subreaper_validated": sys.platform.startswith("linux"),
        "scope": "stdlib subprocess lifecycle only; no Halo, Torch, model, training, or GPU execution",
    }
    write(args.output / "report.json", record)
    sys.stdout.write(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
