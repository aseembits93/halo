"""The stock base/head supervisor refuses drift and incomplete cleanup before another arm."""

import ast
import contextlib
import copy
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from competition.rlvr import stock_reproduce as command
from competition.rlvr import stock_reproduction as outer


@pytest.fixture
def config():
    return {
        "schema": 1,
        "base_revision": outer.BASE,
        "head_revision": "1" * 40,
        "public_dataset": outer.PUBLIC_REPO,
        "public_revision": "2" * 40,
        "public_files_sha256": {name: "3" * 64 for name in outer.FILES},
        "token_arrays_sha256": "4" * 64,
        "code": {
            role: {"path": f"competition/rlvr/{name}.py", "sha256": "5" * 64, "bytes": 1234}
            for role, name in (
                ("driver", "stock_reproduction"),
                ("command", "stock_reproduce"),
                ("probes", "stock_reproduction_cleanup_probes"),
            )
        },
        "phase_seconds": {"prepare": 1200, "base": 2700, "head": 2700, "finalization": 600},
        "competition_test_paths": ["tests/cpu/competition/test_rlvr_stock_reproduction.py"],
    }


def finalized_command(config):
    """Replace only measured constants in a disposable test string; preserve committed source bytes."""
    source = Path(command.__file__).read_text()
    replacements = {
        "PUBLIC_REVISION": config["public_revision"],
        "EXPECTED": config["public_files_sha256"],
        "TOKEN_ARRAYS_SHA256": config["token_arrays_sha256"],
    }
    lines = source.splitlines(keepends=True)
    for node in reversed(ast.parse(source).body):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in replacements:
                assert node.col_offset == 0 and node.end_col_offset == len(lines[node.end_lineno - 1].rstrip("\n"))
                lines[node.lineno - 1 : node.end_lineno] = [f"{name} = {replacements[name]!r}\n"]
    return "".join(lines).encode()


def test_fixed_config_accepts_measured_inputs_but_refuses_partial_or_changed_plan(config, subtests):
    outer.validate_config(config)
    changes = {
        "pending-public-commit": (lambda value: value.update(public_revision=None), "commits are required"),
        "base-used-as-head": (lambda value: value.update(head_revision=outer.BASE), "commits are required"),
        "missing-token-hash": (lambda value: value.update(token_arrays_sha256=None), "must be measured"),
        "missing-public-file": (
            lambda value: value["public_files_sha256"].pop("first-action-tokens.json"),
            "must be measured",
        ),
        "changed-public-data": (lambda value: value.update(public_dataset="someone/other"), "must be measured"),
        "shortened-base": (lambda value: value["phase_seconds"].update(base=2600), "20/45/45/10"),
        "longer-head": (lambda value: value["phase_seconds"].update(head=2800), "20/45/45/10"),
        "undeclared-override": (lambda value: value.update(max_steps=2), "Exact frozen outer config"),
        "no-touched-tests": (lambda value: value.update(competition_test_paths=[]), "freeze the applicable"),
        "test-outside-area": (
            lambda value: value.update(competition_test_paths=["tests/cpu/conventions/test_import_layering.py"]),
            "touched competition CPU",
        ),
        "code-traversal": (
            lambda value: value["code"]["command"].update(path="competition/rlvr/../unreviewed.py"),
            "Invalid authored source identity",
        ),
        "aliased-source-roles": (
            lambda value: value["code"]["driver"].update(path=value["code"]["command"]["path"]),
            "roles cannot alias",
        ),
        "unmeasured-code": (
            lambda value: value["code"]["command"].update(sha256=None),
            "Invalid authored source identity",
        ),
    }
    for name, (mutate, reason) in changes.items():
        with subtests.test(change=name):
            changed = copy.deepcopy(config)
            mutate(changed)
            with pytest.raises(ValueError, match=reason):
                outer.validate_config(changed)


def test_command_accepts_only_bound_measured_constants(config):
    frozen = finalized_command(config)
    outer.validate_command(frozen, config)
    changed = copy.deepcopy(config)
    changed["public_files_sha256"]["groups.jsonl"] = "7" * 64
    with pytest.raises(ValueError, match="constants differ"):
        outer.validate_command(frozen, changed)
    with pytest.raises(ValueError, match="Repeated measured constant"):
        outer.validate_command(frozen + b"\nPUBLIC_REVISION = 'replacement'\n", config)


def test_command_refuses_changed_training_or_cleanup_behavior(config, subtests):
    frozen = finalized_command(config)
    changes = {
        "recipe-validation-bypass": b"\nrequire = lambda *args: None\n",
        "shortened-recipe": b"\nCORRECTED_SEEDS = CORRECTED_SEEDS[:1]\n",
        "disabled-cleanup": b"\nstop_group = lambda process, record: record\n",
        "download-mutation": b"\nDOWNLOAD = DOWNLOAD.replace('token=False', 'token=True')\n",
    }
    for name, addition in changes.items():
        with subtests.test(change=name), pytest.raises(ValueError, match="changed beyond the three"):
            outer.validate_command(frozen + addition, config)


@pytest.fixture
def probe_report():
    names = (
        "alarm-during-timeout-cleanup",
        "leader-exit-with-lingering-descendant",
        "normal-exit-retains-deadline",
        "signal-during-process-startup",
    )
    cases = [
        {
            "case": name,
            "passed": True,
            "group_gone": True,
            "linux_subreaper_exercised": True,
            "halo_or_torch_modules": [],
            "observed": {},
        }
        for name in names
    ]
    cases[-1]["observed"] = [
        {"signal": "SIGALRM", "original_error": "TimeoutError", "child_managed_mask_clear": True, "group_gone": True},
        {"signal": "SIGTERM", "original_error": "SystemExit", "child_managed_mask_clear": True, "group_gone": True},
    ]
    return {
        "passed": True,
        "linux_subreaper_validated": True,
        "draft_sha256": "6" * 64,
        "probe_sha256": outer.PROBES_SHA,
        "cases": cases,
    }


def test_probe_gate_requires_the_actual_linux_cases_and_both_startup_signals(probe_report, subtests):
    outer.validate_probe_report(probe_report, "6" * 64)
    changes = {
        "wrong-command": (lambda value: value.update(draft_sha256="7" * 64), "identity or completion"),
        "wrong-probes": (lambda value: value.update(probe_sha256="7" * 64), "identity or completion"),
        "macos-only": (lambda value: value.update(linux_subreaper_validated=False), "identity or completion"),
        "only-three": (lambda value: value["cases"].pop(), "Every fixed Linux lifecycle case"),
        "four-with-duplicate": (
            lambda value: value["cases"].__setitem__(3, copy.deepcopy(value["cases"][0])),
            "Every fixed Linux lifecycle case",
        ),
        "surviving-fixture": (
            lambda value: value["cases"][1].update(group_gone=False),
            "Every fixed Linux lifecycle case",
        ),
        "wrong-case-platform": (
            lambda value: value["cases"][2].update(linux_subreaper_exercised=False),
            "Every fixed Linux lifecycle case",
        ),
        "missing-term-check": (lambda value: value["cases"][-1]["observed"].pop(), "Startup signal propagation"),
        "lost-original-error": (
            lambda value: value["cases"][-1]["observed"][0].update(original_error="RuntimeError"),
            "Startup signal propagation",
        ),
        "blocked-child-mask": (
            lambda value: value["cases"][-1]["observed"][1].update(child_managed_mask_clear=False),
            "Startup signal propagation",
        ),
        "startup-group-survives": (
            lambda value: value["cases"][-1]["observed"][0].update(group_gone=False),
            "Startup signal propagation",
        ),
    }
    for name, (mutate, reason) in changes.items():
        with subtests.test(change=name):
            changed = copy.deepcopy(probe_report)
            mutate(changed)
            with pytest.raises(ValueError, match=reason):
                outer.validate_probe_report(changed, "6" * 64)


@pytest.fixture
def finished_run(tmp_path, config, monkeypatch):
    if os.geteuid() != 0:
        pytest.skip("The production evidence reader requires root-owned private files in the Halo image")
    run = tmp_path / "literal"
    run.mkdir(mode=0o700)
    evidence = {
        "public-cache.json": {"initial_state": "cold", "initial_top_level_entries": []},
        "inputs.json": {
            "public_revision": config["public_revision"],
            "files_sha256": config["public_files_sha256"],
            "token_arrays_sha256": config["token_arrays_sha256"],
        },
        "token-audit.json": {"status": "passed", "mismatches": 0, "retained_rows": 8},
        "trainer-evidence.json": {
            "gradient_norms": [{"step": step, "grad_norm": step / 10} for step in (1, 2, 3)],
            "changed_tensors_after_first_step": ["fixture.lora_B.weight"],
            "checkpoint_files": {"fixture": {"sha256": "9" * 64}},
        },
        "reload.json": {"finite_logits": True},
        "prefetch-status.json": {"initial_cache_state": "cold", "elapsed_seconds": 1},
    }
    for index, phase in enumerate(("public-download", "token-audit", "stock-training", "checkpoint-and-reload")):
        evidence[phase + "-cleanup.json"] = {
            "child_started": True,
            "group_gone": True,
            "forced_kill": False,
            "error": None,
            "process_group": 710_000 + index,
        }
        evidence[phase + "-status.json"] = {"exit_code": 0, "failure": None}
    for name, value in evidence.items():
        outer.write(run / name, value)
    outer.write(
        run / "completed.json",
        {
            "status": "complete",
            "source_revision": outer.BASE,
            "updates": 3,
            "retained_rows": 8,
            "task_evaluation_performed": False,
            "elapsed_seconds": 120,
            "evidence_sha256": {name: outer.digest(outer.read(run / name)) for name in evidence},
        },
    )
    monkeypatch.setattr(outer, "owned_children", lambda: [])
    return run


def replace_evidence(run, name, mutate):
    path = run / name
    value = outer.parsed(outer.read(path))
    mutate(value)
    path.unlink()
    outer.write(path, value)
    completed_path = run / "completed.json"
    completed = outer.parsed(outer.read(completed_path))
    completed["evidence_sha256"][name] = outer.digest(outer.read(path))
    completed_path.unlink()
    outer.write(completed_path, completed)


def test_completed_run_requires_all_three_real_updates_and_exact_inputs(finished_run, config, subtests):
    helper = SimpleNamespace(group_exists=lambda group: False)
    report = outer.verify_run(finished_run, outer.BASE, "cold", config, helper)
    assert [row["step"] for row in report["gradient_norms"]] == [1, 2, 3]
    changes = {
        "shortened-training": ("trainer-evidence.json", lambda value: value["gradient_norms"].pop()),
        "zero-gradient": ("trainer-evidence.json", lambda value: value["gradient_norms"][1].update(grad_norm=0)),
        "unchanged-adapter": (
            "trainer-evidence.json",
            lambda value: value.update(changed_tensors_after_first_step=[]),
        ),
        "bad-reload": ("reload.json", lambda value: value.update(finite_logits=False)),
        "wrong-dataset": ("inputs.json", lambda value: value.update(public_revision="7" * 40)),
        "token-drift": ("token-audit.json", lambda value: value.update(mismatches=1)),
        "warm-base": ("public-cache.json", lambda value: value.update(initial_state="warm")),
        "false-cold": ("public-cache.json", lambda value: value.update(initial_top_level_entries=["models--fixture"])),
    }
    for name, (filename, mutate) in changes.items():
        with subtests.test(change=name):
            original = outer.read(finished_run / filename)
            completed = outer.read(finished_run / "completed.json")
            try:
                replace_evidence(finished_run, filename, mutate)
                with pytest.raises(ValueError, match="required|evidence differs|cache evidence"):
                    outer.verify_run(finished_run, outer.BASE, "cold", config, helper)
            finally:
                (finished_run / filename).write_bytes(original)
                (finished_run / "completed.json").write_bytes(completed)


def test_zero_exit_leader_never_substitutes_for_inner_group_cleanup(finished_run, config, monkeypatch, subtests):
    helper = SimpleNamespace(group_exists=lambda group: False)
    changes = {
        "forced-kill": lambda value: value.update(forced_kill=True),
        "cleanup-error": lambda value: value.update(error="Fixture cleanup failed"),
        "not-gone": lambda value: value.update(group_gone=False),
    }
    filename = "public-download-cleanup.json"
    for name, mutate in changes.items():
        with subtests.test(change=name):
            original = outer.read(finished_run / filename)
            completed = outer.read(finished_run / "completed.json")
            try:
                replace_evidence(finished_run, filename, mutate)
                with pytest.raises(ValueError, match="cleanup is missing, unsuccessful or unverified"):
                    outer.verify_run(finished_run, outer.BASE, "cold", config, helper)
            finally:
                (finished_run / filename).write_bytes(original)
                (finished_run / "completed.json").write_bytes(completed)
    helper.group_exists = lambda group: group == 710_002
    with pytest.raises(ValueError, match="cleanup is missing, unsuccessful or unverified"):
        outer.verify_run(finished_run, outer.BASE, "cold", config, helper)
    helper.group_exists = lambda group: False
    monkeypatch.setattr(outer, "owned_children", lambda: [{"pid": 123, "process_group": 123, "state": "S"}])
    with pytest.raises(ValueError, match="Adopted descendants remain"):
        outer.verify_run(finished_run, outer.BASE, "cold", config, helper)


def test_missing_cleanup_cannot_be_hidden_by_completed_report(finished_run, config):
    helper = SimpleNamespace(group_exists=lambda group: False)
    filename = "public-download-cleanup.json"
    (finished_run / filename).unlink()
    completed_path = finished_run / "completed.json"
    completed = outer.parsed(outer.read(completed_path))
    completed["evidence_sha256"].pop(filename)
    completed_path.unlink()
    outer.write(completed_path, completed)
    with pytest.raises(FileNotFoundError):
        outer.verify_run(finished_run, outer.BASE, "cold", config, helper)


def test_adopted_cleanup_refuses_supervisor_shared_group(monkeypatch):
    monkeypatch.setattr(outer, "owned_children", lambda: [{"pid": 123, "process_group": os.getpgrp(), "state": "S"}])
    signaled = []
    monkeypatch.setattr(outer.os, "killpg", lambda *args: signaled.append(args))
    helper = SimpleNamespace(
        shield_cleanup=contextlib.nullcontext,
        CLEANUP_TERM_SECONDS=0.1,
        CLEANUP_KILL_SECONDS=0.1,
        group_exists=lambda group: True,
    )
    with pytest.raises(ValueError, match="supervisor-shared process group"):
        outer.recover_adopted(helper)
    assert signaled == []


RECOVERY_CHILD = r"""
import json
import os
from pathlib import Path
import signal
import sys
import time

if sys.argv[2] == 'ignore':
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
record = Path(sys.argv[1])
pending = record.with_suffix('.tmp')
pending.write_text(json.dumps({'pid': os.getpid(), 'process_group': os.getpgrp()}))
pending.replace(record)
time.sleep(30)
"""

RECOVERY_LEADER = r"""
from pathlib import Path
import subprocess
import sys
import time

subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2], sys.argv[3]], start_new_session=True)
end = time.monotonic() + 3
while not Path(sys.argv[2]).exists():
    if time.monotonic() >= end:
        raise TimeoutError('Child fixture did not start')
    time.sleep(0.005)
"""

RECOVERY_SUPERVISOR = r"""
import contextlib
import json
import os
from pathlib import Path
import signal
import sys
from competition.rlvr import stock_reproduce as command
from competition.rlvr import stock_reproduction as outer

root, mode, leader, child = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
command.CLEANUP_TERM_SECONDS = 0.2
command.CLEANUP_KILL_SECONDS = 2
command.adopt_descendants()
try:
    command.launch([sys.executable, '-c', leader, child, str(root / 'child.json'), mode],
                   root, 'leader', dict(os.environ), 5)
    before = outer.owned_children()
    record = json.loads((root / 'child.json').read_text())
    assert any(row['pid'] == record['pid'] for row in before), before
    cleanup = outer.recover_adopted(command)
    after = outer.owned_children()
    assert not after and not command.group_exists(record['process_group']), (after, cleanup)
    (root / 'result.json').write_text(json.dumps({'before': before, 'after': after, 'cleanup': cleanup}))
finally:
    if (root / 'child.json').exists():
        record = json.loads((root / 'child.json').read_text())
        with contextlib.suppress(ProcessLookupError):
            os.killpg(record['process_group'], signal.SIGKILL)
        outer.recover_adopted(command)
"""


@pytest.mark.parametrize("mode", ["terminate", "ignore"])
def test_linux_failure_cleanup_reaps_adopted_separate_session(tmp_path, mode):
    if not sys.platform.startswith("linux"):
        pytest.skip("The outer adoption contract requires Linux /proc and PR_SET_CHILD_SUBREAPER")
    process = subprocess.Popen(
        [sys.executable, "-c", RECOVERY_SUPERVISOR, str(tmp_path), mode, RECOVERY_LEADER, RECOVERY_CHILD],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        output, _ = process.communicate(timeout=12)
        assert process.returncode == 0, output
        record = json.loads((tmp_path / "result.json").read_text())
        assert record["before"] and record["after"] == []
        assert record["cleanup"]["groups_gone"] is True
        assert record["cleanup"]["forced_kill"] is (mode == "ignore")
        child = json.loads((tmp_path / "child.json").read_text())
        assert record["cleanup"]["observed_groups"] == [child["process_group"]]
        assert not command.group_exists(child["process_group"])
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        try:
            if (tmp_path / "child.json").exists():
                group = json.loads((tmp_path / "child.json").read_text())["process_group"]
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(group, signal.SIGKILL)
        finally:
            process.wait(timeout=3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
