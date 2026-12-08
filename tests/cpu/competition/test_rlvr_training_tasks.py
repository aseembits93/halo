"""Independent CPU oracles and reward/staging checks for the separate training contracts."""

import copy
import json
import tomllib

import pytest
import torch

from competition.rlvr.training_tasks import (
    SEED_OFFSETS,
    TASKS,
    VERSION,
    cases,
    prepare_case,
    reference,
    score_report,
    stage_training_tasks,
)
from competition.rlvr.verifier_sources.contour_bench.cases import correctness_cases as eval_contours
from competition.rlvr.verifier_sources.deepselect_bench.cases import correctness_cases as eval_topk


@pytest.mark.parametrize("task_id", TASKS)
def test_fixed_training_decks_have_three_disjoint_balanced_families(task_id):
    deck = cases(task_id)
    assert len(deck) == len({case.id for case in deck}) == 24
    families = {case.family for case in deck}
    assert len(families) == 3
    assert all(sum(case.family == family for case in deck) == 8 for family in families)
    assert all(
        case.layout in {"contiguous", "row_padded", "column_strided", "transposed", "offset_strided"} for case in deck
    )
    if task_id == "train-row-sum":
        assert all(0 <= rows <= 512 and 0 <= columns <= 131072 for rows, columns in (case.shape for case in deck))
        assert not {case.shape for case in deck} & {(case.batch, case.width) for case in eval_topk()}
    else:
        assert all(0 <= size <= 1024 for case in deck for size in case.shape)
        assert not {case.shape for case in deck} & {(case.height, case.width) for case in eval_contours()}


@pytest.mark.parametrize("task_id", TASKS)
def test_all_declared_views_match_independent_integer_and_neighborhood_oracles(task_id):
    for case in cases(task_id):
        prepared = prepare_case(task_id, case, 12345)
        values = prepared.input.tolist()
        assert prepared.expected.is_contiguous()
        assert torch.equal(prepared.backing, prepared.original_backing)
        assert torch.equal(reference(task_id, prepared.input), prepared.expected)
        rows, columns = case.shape
        if task_id == "train-row-sum":
            # Python integers have arbitrary precision; this independently checks int32-overflow cases.
            assert prepared.expected.dtype == torch.int64
            assert prepared.expected.tolist() == [sum(row) for row in values]
        else:
            assert prepared.expected.dtype == torch.uint8 and tuple(prepared.expected.shape) == case.shape
            if rows * columns <= 4096:
                positions = [(row, column) for row in range(rows) for column in range(columns)]
            else:
                positions = [
                    (row, column)
                    for row in (0, 1, rows // 2, rows - 2, rows - 1)
                    for column in (0, 1, columns // 2, columns - 2, columns - 1)
                ]
            for row, column in positions:
                expected = int(
                    any(
                        0 <= y < rows and 0 <= x < columns and values[y][x] != 0
                        for y, x in (
                            (row, column),
                            (row - 1, column),
                            (row + 1, column),
                            (row, column - 1),
                            (row, column + 1),
                        )
                    )
                )
                assert prepared.expected[row, column].item() == expected


@pytest.mark.parametrize("task_id", TASKS)
def test_generation_is_seeded_and_backing_storage_tracks_padding_mutations(task_id):
    case = next(case for case in cases(task_id) if case.layout == "offset_strided")
    first, second = prepare_case(task_id, case, 9), prepare_case(task_id, case, 9)
    assert first.input.storage_offset() == 7
    assert not first.input.is_contiguous()
    assert torch.equal(first.backing, second.backing)
    assert torch.equal(first.expected, second.expected)
    first.backing[0] = 0  # Padding is intentionally initialized and independently retained for mutation checks.
    assert not torch.equal(first.backing, first.original_backing)


def test_cross_dilation_excludes_diagonals_and_does_not_wrap_borders():
    mask = torch.zeros((5, 7), dtype=torch.uint8)
    mask[0, 0] = 173
    output = reference("train-cross-dilation", mask)
    expected = torch.zeros_like(mask)
    expected[0, 0] = expected[0, 1] = expected[1, 0] = 1
    assert torch.equal(output, expected)


def report(task_id, passed_family=None):
    seed = 1000
    return {
        "version": VERSION,
        "task_id": task_id,
        "seed": seed,
        "status": "complete",
        "policy_eligible": True,
        "cases": [
            {
                "id": case.id,
                "seed": seed + index + offset,
                "passed": passed_family is None or case.family == passed_family,
                "policy_violation": False,
            }
            for index, case in enumerate(cases(task_id))
            for offset in SEED_OFFSETS
        ],
    }


@pytest.mark.parametrize("task_id", TASKS)
def test_training_reward_balances_families_without_unmeasured_speed_credit(task_id):
    partial = score_report(report(task_id, "shape_edges"))
    full = score_report(report(task_id))
    assert partial["reward"] == pytest.approx(0.8 / 3)
    assert partial["correctness_complete"] and not partial["full_correctness"]
    assert full["reward"] == 0.8 and full["full_correctness"]
    assert partial["speed_bonus"] == full["speed_bonus"] == 0.0


@pytest.mark.parametrize("change", ["missing", "duplicate", "seed", "policy", "infrastructure", "speed"])
def test_incomplete_corrupt_or_unmeasured_training_evidence_is_refused(change):
    evidence = report("train-row-sum")
    if change == "missing":
        evidence["cases"].pop()
    elif change == "duplicate":
        evidence["cases"][1] = copy.deepcopy(evidence["cases"][0])
    elif change == "seed":
        evidence["cases"][0]["seed"] = False
    elif change == "policy":
        evidence["cases"][0]["policy_violation"] = True
    elif change == "infrastructure":
        evidence["infrastructure_error"] = "CUDA initialization failed"
    else:
        evidence["speed_bonus"] = 0.1
    with pytest.raises(ValueError):
        score_report(evidence)


def test_decided_policy_failure_is_zero_and_unassessed_cases_stay_unassessed():
    evidence = report("train-cross-dilation")
    evidence.update(policy_eligible=False, cases=[])
    result = score_report(evidence)
    assert result["reward"] == 0.0 and result["C_family"] is None
    assert not result["correctness_complete"] and not result["full_correctness"]
    assert all(family["assessed"] == 0 for family in result["families"].values())


def test_training_staging_exposes_contracts_and_unfinished_starters_only(tmp_path):
    output = tmp_path / "training"
    manifest = stage_training_tasks(output)
    assert manifest["split"] == "train" and not manifest["speed_bonus"]
    assert set(manifest["tasks"]) == set(TASKS)
    for task_id, entrypoint in TASKS.items():
        task = output / task_id
        metadata = json.loads((task / "rlvr.json").read_text())
        config = tomllib.loads((task / "task.toml").read_text())
        assert metadata["task_id"] == task_id and metadata["entrypoint"] == entrypoint
        assert manifest["tasks"][task_id]["checks"] == 48
        assert config["metadata"]["split"] == "train" and config["environment"]["gpus"] == 1
        assert "NotImplementedError" in (task / "starter.py").read_text()
        assert {path.name for path in task.iterdir()} == {
            "environment",
            "tests",
            "instruction.md",
            "starter.py",
            "task.toml",
            "rlvr.json",
        }
        assert all(
            word not in (task / "instruction.md").read_text().lower() for word in ("topk", "contour", "flashinfer")
        )
    assert (output / "training-plan.json").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
