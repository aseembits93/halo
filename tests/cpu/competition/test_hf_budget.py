"""Authorization, full-attempt budget bounds, and ambiguous-launch protection."""

import ast
import copy
import json
import traceback
from pathlib import Path
from types import SimpleNamespace

import pytest
from huggingface_hub import HfApi

from competition.rlvr.hf_jobs import (
    BOOTSTRAP,
    encode_launch_spec,
    refresh_jobs,
    reserve_cost,
    save_ledger,
    validate_account,
    validate_ledger,
)


def build_bootstrap_namespace(**values):
    tree = ast.parse(BOOTSTRAP)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    namespace = {"json": json, **values}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "<job-bootstrap>", "exec"), namespace)
    return namespace


def test_upload_excludes_cache_trees_without_losing_raw_evidence(tmp_path):
    retained = {
        "launch.json",
        "eval-corrected/prepare.log",
        "eval-corrected/evaluation/trial-0000/worker/episode/trajectory.json",
        "eval-corrected/evaluation/trial-0000/worker/grading/result.json",
        "eval-corrected/evaluation/trial-0000/worker/submission.py",
        "eval-corrected/.cache-name/record.json",
    }
    excluded = {
        ".cache/uv/CACHEDIR.TAG",
        "eval-corrected/worker-home/.cache/uv/CACHEDIR.TAG",
        "eval-corrected/worker-home/.cache/uv/.gitignore",
        "eval-corrected/worker-home/.cache/uv/archive-v0/package.py",
        "eval-corrected/worker-home/hf/token",
        "eval-corrected/pending.tmp",
    }
    for name in retained | excluded:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic upload fixture")
    calls = []
    namespace = build_bootstrap_namespace(
        api=SimpleNamespace(upload_folder=lambda **options: calls.append(options)),
        spec={"repo": "codecodes123/halo-rlvr-private", "reservation_id": "r"},
        outputs=tmp_path,
    )
    namespace["persist"]()
    assert len(calls) == 1 and calls[0]["repo_type"] == "dataset"
    operations = HfApi(token=False)._prepare_upload_folder_additions(
        folder_path=tmp_path,
        path_in_repo=calls[0]["path_in_repo"],
        ignore_patterns=calls[0]["ignore_patterns"],
    )
    assert {operation.path_in_repo for operation in operations} == {"runs/r/" + name for name in retained}


def test_periodic_upload_logs_bounded_redacted_details(capsys):
    secret = "synthetic-bootstrap-secret"
    failure = ValueError("Rejected " + secret + "\n" + "x" * 1000 + secret)
    waits = iter((False, True))
    errors = []

    def fail():
        raise failure

    namespace = build_bootstrap_namespace(
        token=secret, stop=SimpleNamespace(wait=lambda seconds: next(waits)), upload_errors=errors
    )
    namespace["persist"] = fail
    namespace["periodic_upload"]()
    logged = capsys.readouterr().out
    assert secret not in logged and len(logged.splitlines()) == 1
    detail = json.loads(logged.removeprefix("Artifact upload retry needed: "))
    assert detail["type"] == "ValueError" and len(detail["message"]) == 512
    assert "[REDACTED_HF_TOKEN]" in detail["message"]
    assert errors == ["ValueError"]


def test_final_upload_error_suppresses_unredacted_exception_context():
    secret = "synthetic-bootstrap-secret"

    def fail():
        raise ValueError(secret)

    namespace = build_bootstrap_namespace(token=secret)
    namespace["persist"] = fail
    cleanup = next(node.finalbody for node in ast.parse(BOOTSTRAP).body if isinstance(node, ast.Try))
    final_upload = cleanup[-1]
    with pytest.raises(RuntimeError, match="Final artifact upload failed") as caught:
        exec(compile(ast.Module(body=[final_upload], type_ignores=[]), "<job-bootstrap>", "exec"), namespace)
    assert secret not in "".join(traceback.format_exception(caught.value))
    assert caught.value.__suppress_context__ is True


def build_ledger():
    ledger = json.loads((Path(__file__).resolve().parents[3] / "competition/rlvr/budget.json").read_text())
    ledger["jobs"] = []
    return ledger


def build_hardware(rate=83333):
    return SimpleNamespace(
        name="h200",
        unit_label="minute",
        unit_cost_micro_usd=rate,
        accelerator=SimpleNamespace(type="gpu", model="H200", quantity="1"),
    )


def test_wrong_account_rejected():
    with pytest.raises(ValueError, match="codecodes123"):
        validate_account("aseembits93")


def test_bootstrap_argument_size_is_bounded_before_reservation():
    spec = {"command": ["bash", "competition/rlvr/run_eval.sh"], "inputs": None}
    assert json.loads(encode_launch_spec(spec)) == spec
    with pytest.raises(ValueError, match="argument size"):
        encode_launch_spec({"command": ["x" * (96 * 1024)]})


def test_full_attempt_cost_and_cumulative_cap():
    ledger = build_ledger()
    assert reserve_cost(ledger, build_hardware(), 25, []) == 2083325
    ledger["jobs"] = [{"reservation_id": "prior", "stage": "COMPLETED", "reserved_micro_usd": 69_000_000}]
    with pytest.raises(ValueError, match="remaining USD 70"):
        reserve_cost(ledger, build_hardware(), 13, [])
    assert reserve_cost(ledger, build_hardware(), 12, []) == 999996


@pytest.mark.parametrize("stage", ["SUBMISSION_UNKNOWN", "SUBMITTING", "RUNNING", "STARTING"])
def test_unresolved_launch_blocks_even_when_provider_lists_nothing(stage):
    ledger = build_ledger()
    ledger["jobs"] = [{"reservation_id": "uncertain", "stage": stage, "reserved_micro_usd": 100000}]
    with pytest.raises(ValueError, match="active or unresolved"):
        reserve_cost(ledger, build_hardware(), 1, [])


def test_other_account_job_and_multiple_gpus_block_launch():
    with pytest.raises(ValueError, match="active or unresolved"):
        reserve_cost(build_ledger(), build_hardware(), 1, [object()])
    hardware = build_hardware()
    hardware.accelerator.quantity = "2"
    with pytest.raises(ValueError, match="Only one H200"):
        reserve_cost(build_ledger(), hardware, 1, [])


@pytest.mark.parametrize("minutes", [0, -1, 1.5, True])
def test_bad_timeout_rejected(minutes):
    with pytest.raises(ValueError, match="positive whole"):
        reserve_cost(build_ledger(), build_hardware(), minutes, [])


def test_price_increase_consumes_budget_at_new_rate():
    with pytest.raises(ValueError, match="remaining USD 70"):
        reserve_cost(build_ledger(), build_hardware(rate=100000), 701, [])


def test_policy_budget_cannot_expand():
    ledger = build_ledger()
    ledger["compute_limit_micro_usd"] = 75_000_000
    with pytest.raises(ValueError, match="authorized"):
        validate_ledger(ledger)


def test_terminal_observation_releases_only_wall_clock_upper_bound(monkeypatch):
    ledger = build_ledger()
    ledger["jobs"] = [
        {
            "reservation_id": "r",
            "stage": "SUBMISSION_UNKNOWN",
            "reserved_micro_usd": 2_083_325,
            "submitted_at_unix": 1000,
            "rate_micro_usd_per_minute": 83333,
        }
    ]
    job = SimpleNamespace(
        id="remote", labels={"reservation": "r"}, status=SimpleNamespace(stage="COMPLETED"), created_at=None
    )
    api = SimpleNamespace(list_jobs=lambda **kwargs: [job])
    monkeypatch.setattr("competition.rlvr.hf_jobs.time.time", lambda: 1121)
    assert refresh_jobs(api, ledger) == []
    entry = ledger["jobs"][0]
    assert entry["job_id"] == "remote"
    assert entry["observed_wall_minutes_upper_bound"] == 3
    assert entry["charged_upper_bound_micro_usd"] == 249999
    assert entry["reserved_micro_usd"] == 2083325
    first = copy.deepcopy(entry)
    monkeypatch.setattr("competition.rlvr.hf_jobs.time.time", lambda: 10000)
    refresh_jobs(api, ledger)
    assert entry["charged_upper_bound_micro_usd"] == first["charged_upper_bound_micro_usd"]


def test_nonterminal_cost_cannot_be_reclaimed():
    ledger = build_ledger()
    ledger["jobs"] = [
        {"reservation_id": "r", "stage": "RUNNING", "reserved_micro_usd": 100000, "charged_upper_bound_micro_usd": 1}
    ]
    with pytest.raises(ValueError, match="nonterminal"):
        validate_ledger(ledger)


def test_observed_overrun_is_debited_instead_of_clamped(monkeypatch):
    ledger = build_ledger()
    ledger["jobs"] = [
        {
            "reservation_id": "late",
            "stage": "RUNNING",
            "reserved_micro_usd": 83333,
            "submitted_at_unix": 1000,
            "rate_micro_usd_per_minute": 83333,
        }
    ]
    job = SimpleNamespace(
        id="late-job", labels={"reservation": "late"}, status=SimpleNamespace(stage="COMPLETED"), created_at=None
    )
    monkeypatch.setattr("competition.rlvr.hf_jobs.time.time", lambda: 1121)
    refresh_jobs(SimpleNamespace(list_jobs=lambda **kwargs: [job]), ledger)
    validate_ledger(ledger)
    assert ledger["jobs"][0]["charged_upper_bound_micro_usd"] == 249999


def test_untracked_completed_jobs_require_budget_reconciliation():
    ledger = build_ledger()
    job = SimpleNamespace(id="untracked", labels={}, status=SimpleNamespace(stage="COMPLETED"), created_at=None)
    api = SimpleNamespace(list_jobs=lambda **kwargs: [job])
    with pytest.raises(ValueError, match="active or unresolved"):
        reserve_cost(ledger, build_hardware(), 1, refresh_jobs(api, ledger))


def test_atomic_ledger_retains_reservation(tmp_path):
    path = tmp_path / "budget.json"
    ledger = build_ledger()
    ledger["jobs"] = [{"reservation_id": "r", "stage": "SUBMITTING", "reserved_micro_usd": 100000}]
    save_ledger(path, ledger)
    assert json.loads(path.read_text())["jobs"][0]["stage"] == "SUBMITTING"
    assert not path.with_suffix(".tmp").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
