"""Original case ledgers, reward gates and the trusted capture-to-grade boundary."""

import hashlib
import json
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from competition.rlvr import grading, staging
from competition.rlvr.staging import (
    CONTOUR_RUNTIME_REPLACEMENT,
    REWARD_PROMPT_VERSION,
    REWARD_REPLACEMENTS,
    RUNTIME_PROMPT_VERSION,
    SOURCE_ROOT,
    TASKS,
    derive_instruction,
    stage_tasks,
)
from competition.rlvr.verifier_sources.bench_common.family_rewards import catalog, score
from competition.rlvr.verifier_sources.bench_common.reporting import write_report
from competition.rlvr.verifier_sources.bench_common.request import load_request
from competition.rlvr.verifier_sources.bench_common.rlvr_rewards import TOTALS, components
from competition.rlvr.verifier_sources.contour_bench.cases import correctness_cases as contour_cases
from competition.rlvr.verifier_sources.contour_bench.cases import performance_cases as contour_performance
from competition.rlvr.verifier_sources.contour_bench.reward import performance_gate as contour_gate
from competition.rlvr.verifier_sources.deepselect_bench.cases import correctness_cases as topk_cases
from competition.rlvr.verifier_sources.deepselect_bench.cases import performance_cases as topk_performance
from competition.rlvr.verifier_sources.deepselect_bench.reward import performance_gate as topk_gate


def complete_report(task, families=(), source="", seed=31415):
    ledger = [
        {"id": name, "seed": seed + index + offset, "passed": family in families, "policy_violation": False}
        for index, (name, family) in enumerate(catalog(task).items())
        for offset in (0, 104729)
    ]
    report = {
        "task": task,
        "seed": seed,
        "grading_protocol": "full-deck-v1",
        "reward_version": "graded-v1",
        "profile": "full",
        "source_code": source,
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "status": "failed",
        "submission_policy": {"status": "passed"},
        "correctness": {
            "passed": sum(row["passed"] for row in ledger),
            "total": TOTALS[task],
            "attempted": len(ledger),
            "complete": True,
        },
        "correctness_cases": ledger,
        "timing_complete": False,
        "performance_gate": None,
        "reward": 0,
    }
    report["reward_components"] = components(report, task)
    report["rlvr_reward"] = report["reward_components"]["R"]
    return report


def test_hidden_verifier_request_requires_private_file(tmp_path):
    path = tmp_path / "request.json"
    values = {
        "task": "deepselect-topk",
        "seed": 123456789,
        "implementation": str(tmp_path / "submission.py"),
        "output": str(tmp_path / "result.json"),
        "transport": "cuda-ipc",
    }
    path.write_text(json.dumps(values))
    path.chmod(0o644)
    with pytest.raises(ValueError, match="private bounded"):
        load_request(path, TOTALS)
    path.chmod(0o600)
    assert vars(load_request(path, TOTALS)) == values
    values["seed"] = True
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError, match="seed"):
        load_request(path, TOTALS)


@pytest.mark.parametrize(
    ("task", "deck", "counts"),
    [
        (
            "deepselect-topk",
            topk_cases,
            {"contract_edges": 32, "production_shapes": 6, "production_distributions": 60},
        ),
        (
            "opencv-contours",
            contour_cases,
            {"micro_topologies": 512, "structure_and_edges": 48, "production_shapes": 18},
        ),
    ],
)
def test_original_full_deck_order_and_family_denominators(task, deck, counts):
    families = catalog(task)
    assert list(families) == [case.id for case in deck()]
    assert {name: sum(value == name for value in families.values()) for name in counts} == counts
    assert len(deck()) * 2 == TOTALS[task]


def test_partial_contour_reward_keeps_original_family_and_raw_scores_distinct():
    report = complete_report("opencv-contours", ["micro_topologies"])
    result = score(report, "opencv-contours")
    assert result["score"] == pytest.approx(0.8 / 3)
    assert result["training_reward"] == pytest.approx(0.8 * 1024 / 1156)
    assert result["S"] == result["B"] == 0


@pytest.mark.parametrize("change", ["missing", "duplicate", "wrong_seed", "infrastructure"])
def test_ledger_corruption_never_becomes_a_reward(change):
    report = complete_report("deepselect-topk")
    if change == "missing":
        report["correctness_cases"].pop()
    elif change == "duplicate":
        report["correctness_cases"][1] = dict(report["correctness_cases"][0])
    elif change == "wrong_seed":
        report["correctness_cases"][0]["seed"] += 1
    else:
        report["correctness_cases"][0]["error"] = "CUDA out of memory"
    with pytest.raises(ValueError):
        score(report, "deepselect-topk")


def test_original_topk_gate_times_six_cases_but_scores_five_dense_cases():
    candidate = [{**case.to_dict(), "median_us": 1.0} for case in topk_performance()]
    baseline = [{**case.to_dict(), "median_us": 2.0} for case in topk_performance()]
    candidate[-1]["median_us"] = 1e6  # Ragged is a recorded timing diagnostic, never a scored dense case.
    gate = topk_gate(candidate, baseline)
    assert len(gate["case_speedups"]) == 5 and gate["passed"]
    assert gate["thresholds"] == {"dense_geomean": 1.1, "each_family": 1.0, "each_dense_case": 0.5}
    candidate[0]["median_us"] = 5.0
    assert not topk_gate(candidate, baseline)["passed"]


def test_original_contour_gate_preserves_six_cases_and_thresholds():
    candidate = [{**case.to_dict(), "median_us": 1.0} for case in contour_performance()]
    baseline = [{**case.to_dict(), "median_us": 2.0} for case in contour_performance()]
    gate = contour_gate(candidate, baseline)
    assert len(gate["case_speedups"]) == 6 and gate["passed"]
    assert gate["thresholds"] == {"geomean": 1.2, "each_case": 0.5}
    with pytest.raises(ValueError, match="complete scored deck"):
        contour_gate(candidate[:-1], baseline)


@pytest.mark.parametrize("task_id", TASKS)
def test_prompt_derivation_changes_only_explicitly_scoped_reward_text(task_id):
    approved = {
        "deepselect-topk": (
            "The Harbor reward is **1 when correctness, automated policy checks, and the performance\n"
            "goal below all pass, 0 otherwise**.",
            "The ragged case must remain correct and is timed, but cannot improve this reward's\n"
            "aggregate: the score isolates dense token sampling.",
        ),
        "opencv-contours": ("Reward 1 requires", "A correct slower solution gets reward 0."),
    }
    replacements = REWARD_REPLACEMENTS[task_id]
    assert tuple(before for before, _ in replacements) == approved[task_id]
    original = (SOURCE_ROOT / task_id / "instruction.md").read_bytes()
    derived = derive_instruction(task_id, original)
    assert derived != original
    assert b"**0.8 * C_family**" in derived
    assert b"**0.8 + 0.15 * S + 0.05 * B**" in derived
    # Restore just the approved spans. Every contract, threshold and other byte must be unchanged.
    restored = derived
    for before, after in reversed(replacements):
        assert restored.count(after.encode()) == 1
        restored = restored.replace(after.encode(), before.encode(), 1)
    assert restored == original


@pytest.mark.parametrize("task_id", TASKS)
def test_prompt_derivation_refuses_changed_or_ambiguous_source_wording(task_id):
    original = (SOURCE_ROOT / task_id / "instruction.md").read_bytes()
    before = REWARD_REPLACEMENTS[task_id][0][0].encode()
    for changed in (original.replace(before, b"Another reward contract"), original + before):
        with pytest.raises(ValueError, match="Pinned reward wording changed"):
            derive_instruction(task_id, changed)


def test_task_staging_preserves_original_archives_and_declares_native_bridge(tmp_path):
    output = tmp_path / "tasks"
    report = stage_tasks(output)
    for task, entrypoint in TASKS.items():
        staged, original = output / task, SOURCE_ROOT / task
        original_prompt = (original / "instruction.md").read_bytes()
        derived_prompt = (staged / "instruction.md").read_bytes()
        assert (staged / "original_instruction.md").read_bytes() == original_prompt
        assert derived_prompt == derive_instruction(task, original_prompt)
        assert (staged / "starter.py").read_bytes() == (original / "environment/starter.py.txt").read_bytes()
        assert (staged / "original_task.toml").read_bytes() == (original / "original_task.toml").read_bytes()
        config = tomllib.loads((staged / "task.toml").read_text())
        assert config["schema_version"] == "1.4" and config["environment"]["gpus"] == 1
        assert config["verifier"]["environment_mode"] == "shared"
        assert all(config[section]["network_mode"] == "no-network" for section in ("environment", "agent", "verifier"))
        assert report["tasks"][task]["entrypoint"] == entrypoint
        metadata = json.loads((staged / "rlvr.json").read_text())
        assert metadata["instruction_adaptation"] == REWARD_PROMPT_VERSION
        assert metadata["original_instruction_sha256"] == hashlib.sha256(original_prompt).hexdigest()
        assert metadata["instruction_sha256"] == hashlib.sha256(derived_prompt).hexdigest()
        assert report["tasks"][task] == metadata
        assert report["files"][f"{task}/original_instruction.md"] == metadata["original_instruction_sha256"]
        assert report["files"][f"{task}/instruction.md"] == metadata["instruction_sha256"]
        assert "exit 2" in (staged / "tests" / "test.sh").read_text()
        assert not any((staged / name).exists() for name in ("cases.py", "reference.py", "reward.txt"))
    with pytest.raises(FileExistsError):
        stage_tasks(output)


def test_separate_policy_arms_receive_identical_derived_prompts(tmp_path):
    base = stage_tasks(tmp_path / "base")
    trained = stage_tasks(tmp_path / "trained")
    for task in TASKS:
        assert base["tasks"][task]["instruction_sha256"] == trained["tasks"][task]["instruction_sha256"]
        assert (tmp_path / "base" / task / "instruction.md").read_bytes() == (
            tmp_path / "trained" / task / "instruction.md"
        ).read_bytes()


def test_public_runtime_adapts_only_declared_versions_and_preserves_archives(tmp_path, monkeypatch):
    monkeypatch.setattr(
        staging,
        "load_reference_runtime",
        lambda manifest: {
            "public_pythonpath": "/public/opencv-numpy",
            "record": {"manifest_sha256": "verified-manifest"},
        },
    )
    output = tmp_path / "tasks"
    report = stage_tasks(output, reference_manifest=tmp_path / "reference.json")
    assert report["reference_manifest_sha256"] == "verified-manifest"
    for task in TASKS:
        original = (SOURCE_ROOT / task / "instruction.md").read_bytes()
        derived = (output / task / "instruction.md").read_bytes()
        assert (output / task / "original_instruction.md").read_bytes() == original
        assert report["tasks"][task]["runtime_adaptation"] == RUNTIME_PROMPT_VERSION
        if task == "opencv-contours":
            before, after = (part.encode() for part in CONTOUR_RUNTIME_REPLACEMENT)
            assert derived.count(after) == 1 and before not in derived
            derived = derived.replace(after, before, 1)
        assert derived == derive_instruction(task, original)


def test_staging_refuses_to_promise_missing_public_self_test_dependencies(tmp_path, monkeypatch):
    monkeypatch.setattr(staging, "load_reference_runtime", lambda manifest: {"public_pythonpath": None})
    output = tmp_path / "tasks"
    with pytest.raises(ValueError, match="public OpenCV"):
        stage_tasks(output, reference_manifest=tmp_path / "reference.json")
    assert not output.exists()


def test_grader_activates_dependencies_in_a_fresh_fixed_launcher_without_seed_in_argv(tmp_path, monkeypatch):
    manifest = str(tmp_path / "reference.json")
    environment = {
        "RLVR_REFERENCE_MANIFEST": manifest,
        "PYTHONPATH": "/private/source",
        "FLASHINFER_WORKSPACE_BASE": "/private/cache",
    }
    monkeypatch.setenv("RLVR_REFERENCE_MANIFEST", manifest)
    monkeypatch.setattr(grading, "runtime_environment", lambda value: environment if value == manifest else None)
    launches = []
    monkeypatch.setattr(
        grading.subprocess,
        "Popen",
        lambda command, **options: (
            launches.append((command, options)) or SimpleNamespace(wait=lambda timeout: 0, poll=lambda: 0)
        ),
    )
    submission = tmp_path / "submission.py"
    grading._run_grader("deepselect-topk", 987654321, submission, tmp_path)
    command, options = launches[0]
    assert command[1:5] == ["-P", "-m", "competition.rlvr.reference_runtime", "grade"]
    assert "987654321" not in " ".join(command) and str(submission) not in command
    assert options["env"] == environment
    request = load_request(tmp_path / "request.json", TOTALS)
    assert request.seed == 987654321 and request.implementation == str(submission)


@pytest.fixture
def captured(tmp_path):
    output = tmp_path / "episode"
    output.mkdir(mode=0o700)
    source = "def topk(x, k):\n    return None\n"
    submission = output / "submission.py"
    submission.write_text(source)
    capture = {
        "status": "eligible",
        "path": str(submission),
        "entrypoint": "topk",
        "sha256": hashlib.sha256(source.encode()).hexdigest(),
        "bytes": len(source.encode()),
    }
    (output / "captured.json").write_text(json.dumps(capture))
    return {
        "schema": 1,
        "operation": "grade",
        "task_id": "deepselect-topk",
        "seed": 31415,
        "output_directory": str(output),
    }


def test_invalid_capture_retains_zero_score_without_inventing_case_results(captured):
    output = Path(captured["output_directory"])
    (output / "captured.json").write_text(json.dumps({"status": "policy_failure", "reason": "missing_entrypoint"}))
    response = grading.grade_submission(captured)
    assert response["rewards"] == {"reward": 0.0}
    assert response["graded_result"]["correctness_cases"] == []
    assert response["family_score"]["C_family"] is None


def test_changed_trusted_capture_is_an_error_before_grader_launch(captured):
    output = Path(captured["output_directory"])
    (output / "submission.py").write_text("def topk(x, k):\n    return True\n")
    with pytest.raises(ValueError, match="changed"):
        grading.grade_submission(captured)
    assert not (output / "grading").exists()


@pytest.mark.parametrize("infrastructure", [False, True])
def test_protected_report_is_independently_scored_and_infrastructure_is_unresolved(
    captured, monkeypatch, infrastructure
):
    def run(task, seed, submission, directory):
        report = complete_report(task, ["contract_edges"], submission.read_text(), seed)
        if infrastructure:
            report["status"] = "infrastructure_error"
        write_report(directory / "result.json", report)

    monkeypatch.setattr(grading, "_run_grader", run)
    if infrastructure:
        with pytest.raises(ValueError, match="infrastructure"):
            grading.grade_submission(captured)
        directory = Path(captured["output_directory"]) / "grading"
        assert (directory / "infrastructure.json").exists()
        assert not (directory / "response.json").exists()
    else:
        response = grading.grade_submission(captured)
        assert response["rewards"]["reward"] == pytest.approx(0.8 / 3)
        assert response["graded_result"]["correctness"]["attempted"] == 196


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
