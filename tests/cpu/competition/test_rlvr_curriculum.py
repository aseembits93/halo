"""Scaffolded contracts retain canonical assets, complete rewards, and independent integer expectations."""

import ast
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
import torch

from competition.rlvr.training_tasks import (
    CURRICULUM_TASKS,
    SEED_OFFSETS,
    SOURCE_ROOT,
    TASKS,
    VERSION,
    cases,
    entrypoint,
    prepare_case,
    reference,
    score_report,
    stage_training_tasks,
    task_set,
    training_manifest,
)
from competition.rlvr.verifier_sources.bench_common.policy import check_source


def test_profile_selection_preserves_original_default_and_rejects_unlisted_profiles(tmp_path):
    assert TASKS == {"train-row-sum": "row_sum", "train-cross-dilation": "cross_dilate"}
    assert task_set() == TASKS
    assert task_set("scaffolded-v1") == CURRICULUM_TASKS
    assert task_set("scaffolded-v2") == CURRICULUM_TASKS
    selected = task_set("scaffolded-v1")
    selected.clear()
    assert len(task_set("scaffolded-v1")) == 2
    for profile in ("scaffolded", "", None):
        with pytest.raises(ValueError, match="profile"):
            stage_training_tasks(tmp_path / "refused", profile=profile)
        assert not (tmp_path / "refused").exists()
    with pytest.raises(ValueError, match="Unknown"):
        entrypoint("arbitrary-code")


@pytest.mark.parametrize("task_id", CURRICULUM_TASKS)
def test_curriculum_decks_are_nonempty_contiguous_balanced_and_match_torch_int64_oracles(task_id):
    deck = cases(task_id)
    assert len(deck) == len({case.id for case in deck}) == 24
    assert sorted(Counter(case.family for case in deck).values()) == [8, 8, 8]
    assert SEED_OFFSETS == (0, 7919)
    for case in deck:
        assert case.layout == "contiguous" and 1 <= case.shape[0] <= 128 and 1 <= case.shape[1] <= 512
        for seed in (42, 42 + SEED_OFFSETS[1]):
            prepared = prepare_case(task_id, case, seed)
            assert prepared.input.is_contiguous() and prepared.input.dtype == torch.int32
            assert prepared.input.shape == case.shape and prepared.input.storage_offset() == 0
            assert prepared.expected.dtype == torch.int64 and prepared.expected.is_contiguous()
            promoted = prepared.input.to(torch.int64)
            expected = promoted * 3 - 7 if task_id == "train-affine-int" else promoted.sum(dim=1)
            assert torch.equal(prepared.expected, expected)
            assert torch.equal(prepared.backing, prepared.original_backing)
            assert (prepared.expected != -(2**63)).all()
    random_case = next(case for case in deck if case.distribution == "wide")
    first = prepare_case(task_id, random_case, 17)
    second = prepare_case(task_id, random_case, 18)
    assert not torch.equal(first.input, second.input)
    assert torch.equal(first.input, prepare_case(task_id, random_case, 17).input)


@pytest.mark.parametrize("task_id", CURRICULUM_TASKS)
def test_curriculum_cpu_reference_rejects_inputs_outside_its_contract(task_id):
    for values in (
        torch.empty((0, 3), dtype=torch.int32),
        torch.empty((2, 3), dtype=torch.int64),
        torch.zeros((3, 4), dtype=torch.int32).t(),
    ):
        with pytest.raises(ValueError):
            reference(task_id, values)


@pytest.mark.parametrize("profile", ["original-v1", "scaffolded-v1", "scaffolded-v2"])
def test_canonical_manifest_matches_exact_staged_bytes_and_contains_no_fixture_solutions(tmp_path, profile):
    output = tmp_path / "tasks"
    stage_training_tasks(output, profile=profile)
    manifest = json.loads((output / "training-plan.json").read_text())
    assert manifest == training_manifest(profile)
    assert manifest["version"] == VERSION and not manifest["speed_bonus"]
    assert set(manifest["tasks"]) == set(task_set(profile))
    if profile == "original-v1":
        assert manifest["schema"] == 1 and "task_profile" not in manifest
    else:
        assert manifest["schema"] == 2 and manifest["task_profile"] == profile
    for name, digest in manifest["files"].items():
        source = (output / name).read_bytes()
        assert hashlib.sha256(source).hexdigest() == digest
        assert b"PROBE_MODE" not in source and b"halo_curriculum_verifier_fixture" not in source
        assert b"integer_values" not in source
    for task_id in task_set(profile):
        task = output / task_id
        assert manifest["tasks"][task_id]["checks"] == 48
        assert not any((task / "environment").iterdir())
        if profile != "original-v1":
            starter = (task / "starter.py").read_text()
            assert check_source(starter) == ["cuda_cpp"]
            assert "INT64_MIN" in starter and "getCurrentCUDAStream" in starter
            assert "cat > /app/submission.py <<'PY'" in (task / "instruction.md").read_text()
            assert manifest["tasks"][task_id]["entrypoint"] == CURRICULUM_TASKS[task_id]


def test_corrected_staging_changes_only_instructions_and_embeds_exact_unfinished_source(tmp_path, subtests):
    original, corrected = tmp_path / "v1", tmp_path / "v2"
    before = stage_training_tasks(original, profile="scaffolded-v1")
    after = stage_training_tasks(corrected, profile="scaffolded-v2")
    assert before["version"] == after["version"] == VERSION
    assert before["files"].keys() == after["files"].keys()
    for task_id in CURRICULUM_TASKS:
        with subtests.test(task_id=task_id):
            source = SOURCE_ROOT / task_id
            assert (original / task_id / "instruction.md").read_bytes() == (source / "instruction.md").read_bytes()
            starter = (source / "starter.py.txt").read_bytes()
            assert (corrected / task_id / "starter.py").read_bytes() == starter
            instruction = (corrected / task_id / "instruction.md").read_bytes()
            assert b"already exists at `/app/submission.py`" in instruction
            assert b"starter.py" not in instruction and b"starter.cu" not in instruction
            prose, separator, fenced = instruction.partition(b"```python\n")
            embedded, closing, remainder = fenced.partition(b"```\n")
            assert separator and closing and not remainder
            assert embedded == starter
            assert prose == (source / "instruction_scaffolded_v2.md").read_bytes() + b"\n"
            old, new = before["tasks"][task_id].copy(), after["tasks"][task_id].copy()
            assert old.pop("instruction_sha256") != new.pop("instruction_sha256")
            assert old == new
    for name in before["files"]:
        if Path(name).name not in {"instruction.md", "rlvr.json"}:
            assert (original / name).read_bytes() == (corrected / name).read_bytes()


@pytest.mark.parametrize("task_id", CURRICULUM_TASKS)
def test_partial_curriculum_reward_uses_all_three_families_and_two_seed_checks(task_id):
    report = {
        "version": VERSION,
        "task_id": task_id,
        "seed": 19,
        "status": "complete",
        "policy_eligible": True,
        "cases": [
            {
                "id": case.id,
                "seed": 19 + index + offset,
                "passed": case.family == "shape_edges",
                "policy_violation": False,
            }
            for index, case in enumerate(cases(task_id))
            for offset in SEED_OFFSETS
        ],
    }
    score = score_report(report)
    assert score["reward"] == pytest.approx(0.8 / 3)
    assert score["correctness_complete"] and not score["full_correctness"]
    assert score["speed_bonus"] == 0
    report["cases"].pop()
    with pytest.raises(ValueError, match="every declared case"):
        score_report(report)


def test_training_endpoint_allows_only_the_four_declared_callables():
    source = Path(__file__).resolve().parents[3] / "competition/rlvr/training_endpoint.py"
    assignment = next(
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "ENTRYPOINTS" for target in node.targets)
    )
    assert isinstance(assignment.value, ast.Call) and assignment.value.func.id == "frozenset"
    assert ast.literal_eval(assignment.value.args[0]) == set(TASKS.values()) | set(CURRICULUM_TASKS.values())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
