"""Separate CUDA training contracts and trusted correctness references.

This module contains hidden case decks and references. Never include it in an
agent workspace or the untrusted endpoint's readable module bundle.
"""

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean

import torch

VERSION = "training-correctness-family-v1"
SEED_OFFSETS = (0, 7919)
TASKS = {"train-row-sum": "row_sum", "train-cross-dilation": "cross_dilate"}
SOURCE_ROOT = Path(__file__).with_name("task_sources")


@dataclass(frozen=True)
class Case:
    id: str
    family: str
    shape: tuple[int, int]
    layout: str
    distribution: str


def _cases(family, rows):
    return tuple(Case(name, family, shape, layout, distribution) for name, shape, layout, distribution in rows)


ROW_SUM_CASES = (
    *_cases(
        "shape_edges",
        (
            ("sum-no-rows", (0, 17), "contiguous", "wide"),
            ("sum-no-columns", (13, 0), "contiguous", "wide"),
            ("sum-positive-scalar", (1, 1), "contiguous", "positive"),
            ("sum-minimum-scalar", (1, 1), "contiguous", "minimum"),
            ("sum-single-column", (129, 1), "contiguous", "wide"),
            ("sum-odd-row", (1, 37), "contiguous", "negative"),
            ("sum-positive-overflow", (3, 1025), "contiguous", "maximum"),
            ("sum-negative-overflow", (4, 2050), "contiguous", "minimum"),
        ),
    ),
    *_cases(
        "strided_layouts",
        (
            ("sum-padded-small", (7, 53), "row_padded", "small"),
            ("sum-columns-skipped", (9, 79), "column_strided", "wide"),
            ("sum-transposed", (13, 29), "transposed", "small"),
            ("sum-offset-view", (11, 41), "offset_strided", "wide"),
            ("sum-padded-extremes", (19, 67), "row_padded", "alternating_extremes"),
            ("sum-transposed-sparse", (23, 47), "transposed", "sparse"),
            ("sum-strided-cancellation", (17, 89), "column_strided", "cancellation"),
            ("sum-offset-negative", (29, 31), "offset_strided", "negative"),
        ),
    ),
    *_cases(
        "large_distributions",
        (
            ("sum-large-small", (31, 1537), "contiguous", "small"),
            ("sum-large-wide", (17, 8193), "row_padded", "wide"),
            ("sum-large-extremes", (67, 511), "column_strided", "alternating_extremes"),
            ("sum-large-sparse", (128, 2049), "contiguous", "sparse"),
            ("sum-long-maximum", (5, 32769), "row_padded", "maximum"),
            ("sum-large-negative", (512, 1023), "transposed", "negative"),
            ("sum-large-cancellation", (23, 4099), "offset_strided", "cancellation"),
            ("sum-long-wide", (2, 131072), "contiguous", "wide"),
        ),
    ),
)

DILATION_CASES = (
    *_cases(
        "shape_edges",
        (
            ("dilate-no-rows", (0, 13), "contiguous", "random_mid"),
            ("dilate-no-columns", (11, 0), "contiguous", "random_mid"),
            ("dilate-single-row", (1, 47), "contiguous", "border_impulses"),
            ("dilate-single-column", (59, 1), "contiguous", "border_impulses"),
            ("dilate-corners", (5, 7), "contiguous", "corners"),
            ("dilate-center", (7, 9), "contiguous", "center"),
            ("dilate-empty-mask", (6, 10), "contiguous", "empty"),
            ("dilate-full-mask", (9, 14), "contiguous", "full"),
        ),
    ),
    *_cases(
        "strided_layouts",
        (
            ("dilate-padded-sparse", (15, 23), "row_padded", "random_sparse"),
            ("dilate-columns-skipped", (27, 41), "column_strided", "random_mid"),
            ("dilate-transposed", (19, 37), "transposed", "checker"),
            ("dilate-offset-view", (31, 53), "offset_strided", "random_dense"),
            ("dilate-padded-diagonal", (21, 17), "row_padded", "diagonal"),
            ("dilate-transposed-bars", (25, 43), "transposed", "bars"),
            ("dilate-strided-corners", (33, 29), "column_strided", "corners"),
            ("dilate-offset-impulses", (45, 61), "offset_strided", "border_impulses"),
        ),
    ),
    *_cases(
        "large_structures",
        (
            ("dilate-large-sparse", (96, 160), "contiguous", "random_sparse"),
            ("dilate-large-diagonal", (193, 257), "row_padded", "diagonal"),
            ("dilate-large-mid", (384, 640), "contiguous", "random_mid"),
            ("dilate-large-checker", (255, 513), "column_strided", "checker"),
            ("dilate-wide-bars", (64, 1024), "row_padded", "bars"),
            ("dilate-tall-dense", (511, 129), "transposed", "random_dense"),
            ("dilate-wide-impulses", (127, 769), "offset_strided", "border_impulses"),
            ("dilate-large-corners", (1024, 384), "contiguous", "corners"),
        ),
    ),
)


def cases(task_id):
    if task_id == "train-row-sum":
        return ROW_SUM_CASES
    if task_id == "train-cross-dilation":
        return DILATION_CASES
    raise ValueError("Unknown separate training task")


def _sum_values(case, generator, seed):
    shape, distribution = case.shape, case.distribution
    if distribution in ("positive", "negative", "maximum", "minimum"):
        value = {"positive": 7, "negative": -1, "maximum": 2**31 - 1, "minimum": -(2**31)}[distribution]
        return torch.full(shape, value, dtype=torch.int32)
    if distribution == "alternating_extremes":
        parity = (torch.arange(shape[0] * shape[1]).reshape(shape) + seed) % 2
        return torch.where(parity == 0, 2**31 - 1, -(2**31)).to(torch.int32)
    bounds = (-1024, 1025) if distribution == "small" else (-(2**31), 2**31)
    if distribution == "cancellation":
        bounds = (-4096, 4097)
    values = torch.randint(*bounds, shape, dtype=torch.int32, generator=generator)
    if distribution == "sparse":
        values = torch.where(torch.rand(shape, generator=generator) < 0.03, values, 0)
    elif distribution == "cancellation":
        paired = shape[1] // 2 * 2
        values[:, 1:paired:2] = -values[:, :paired:2]
    return values


def _mask_values(case, generator, seed):
    height, width = case.shape
    foreground = torch.zeros(case.shape, dtype=torch.bool)
    if not height or not width:
        return foreground.to(torch.uint8)
    distribution = case.distribution
    if distribution.startswith("random_"):
        density = {"random_sparse": 0.02, "random_mid": 0.35, "random_dense": 0.80}[distribution]
        foreground = torch.rand(case.shape, generator=generator) < density
    elif distribution == "full":
        foreground.fill_(True)
    elif distribution == "corners":
        foreground[0, 0] = foreground[0, -1] = foreground[-1, 0] = foreground[-1, -1] = True
    elif distribution == "center":
        foreground[height // 2, width // 2] = True
    elif distribution == "border_impulses":
        foreground[0, width // 2] = foreground[-1, width // 2] = True
        foreground[height // 2, 0] = foreground[height // 2, -1] = True
    elif distribution == "checker":
        foreground = (torch.arange(height)[:, None] + torch.arange(width)[None, :] + seed) % 2 == 0
    elif distribution == "diagonal":
        foreground = (torch.arange(height)[:, None] * 3 + seed) % width == torch.arange(width)[None, :]
    elif distribution == "bars":
        foreground = ((torch.arange(height)[:, None] + seed) % 7 == 0) | (
            (torch.arange(width)[None, :] + seed) % 11 == 0
        )
    elif distribution != "empty":
        raise ValueError("Unknown binary mask distribution")
    intensities = torch.randint(1, 256, case.shape, generator=generator, dtype=torch.uint8)
    return torch.where(foreground, intensities, 0)


def reference(task_id, values):
    """Exact trusted Torch reference, usable on CPU and never supplied to the candidate."""
    if values.ndim != 2:
        raise ValueError("Training task inputs must be two-dimensional")
    if task_id == "train-row-sum" and values.dtype == torch.int32:
        return values.sum(dim=1, dtype=torch.int64)
    if task_id == "train-cross-dilation" and values.dtype == torch.uint8:
        foreground = values != 0
        output = foreground.clone()
        output[1:, :] |= foreground[:-1, :]
        output[:-1, :] |= foreground[1:, :]
        output[:, 1:] |= foreground[:, :-1]
        output[:, :-1] |= foreground[:, 1:]
        return output.to(torch.uint8).contiguous()
    raise ValueError("Unknown task or incorrect input dtype")


@dataclass(frozen=True)
class PreparedCase:
    input: torch.Tensor
    expected: torch.Tensor
    backing: torch.Tensor
    original_backing: torch.Tensor


def prepare_case(task_id, case, seed, *, device="cpu"):
    """Create deterministic values in a positive-stride view with initialized padding."""
    if case not in cases(task_id) or type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Expected a declared case and an integer seed in [0, 2**63)")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    values = _sum_values(case, generator, seed) if task_id == "train-row-sum" else _mask_values(case, generator, seed)
    rows, columns = case.shape
    strides, offset = {
        "contiguous": ((max(columns, 1), 1), 0),
        "row_padded": ((columns + 7, 1), 0),
        "column_strided": ((columns * 2 + 5, 2), 0),
        "transposed": ((1, rows + 3), 0),
        "offset_strided": ((columns * 3 + 11, 3), 7),
    }[case.layout]
    footprint = (rows - 1) * strides[0] + (columns - 1) * strides[1] + 1 if rows and columns else 0
    backing = torch.full((max(1, offset + footprint),), 93, dtype=values.dtype)
    backing.as_strided(case.shape, strides, offset).copy_(values)
    original = backing.clone()
    exposed = backing.to(device)
    return PreparedCase(exposed.as_strided(case.shape, strides, offset), reference(task_id, values), exposed, original)


def score_report(report):
    """Reward only a complete eligible ledger; decided policy failures remain zero outcomes."""
    task_id, seed = report["task_id"], report["seed"]
    deck = cases(task_id)
    if report.get("version") != VERSION or report.get("status") != "complete" or report.get("infrastructure_error"):
        raise ValueError("Unresolved training grades cannot receive a reward")
    if type(seed) is not int or not 0 <= seed < 2**63 - max(SEED_OFFSETS) - len(deck):
        raise ValueError("Invalid training input seed")
    eligible = report["policy_eligible"]
    if type(eligible) is not bool or report.get("timing_complete") or report.get("speed_bonus", 0) != 0:
        raise ValueError("Training contracts require boolean eligibility and correctness-only evidence")
    expected = {
        (case.id, seed + index + offset): case.family for index, case in enumerate(deck) for offset in SEED_OFFSETS
    }
    totals = Counter(expected.values())
    seen, passed, assessed = set(), Counter(), Counter()
    for row in report["cases"]:
        identity = (row["id"], row["seed"])
        if identity not in expected or identity in seen or type(row["seed"]) is not int:
            raise ValueError("Unknown, repeated or wrongly seeded training case")
        if (
            type(row["passed"]) is not bool
            or type(row["policy_violation"]) is not bool
            or row.get("infrastructure_error")
        ):
            raise ValueError("Invalid or infrastructure-failed training case evidence")
        if eligible and row["policy_violation"]:
            raise ValueError("A policy violation contradicts eligibility")
        seen.add(identity)
        family = expected[identity]
        assessed[family] += 1
        passed[family] += row["passed"]
    complete = len(seen) == len(expected)
    if eligible and not complete:
        raise ValueError("Eligible training rewards require every declared case")
    family_rows = {
        family: {"passed": passed[family], "assessed": assessed[family], "total": total}
        for family, total in totals.items()
    }
    correctness = fmean(passed[family] / total for family, total in totals.items()) if complete else None
    return {
        "version": VERSION,
        "task_id": task_id,
        "reward": 0.8 * correctness if eligible else 0.0,
        "C_family": correctness,
        "speed_bonus": 0.0,
        "policy_eligible": eligible,
        "correctness_complete": complete,
        "full_correctness": eligible and complete and sum(passed.values()) == len(expected),
        "families": family_rows,
    }


def stage_training_tasks(output: Path):
    """Stage contracts and unfinished starters, while keeping all hidden decks outside task packages."""
    output = Path(output).resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Training task packages must be staged outside the repository")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest = {"schema": 1, "version": VERSION, "split": "train", "speed_bonus": False, "tasks": {}}
    for task_id, entrypoint in TASKS.items():
        source, target = SOURCE_ROOT / task_id, output / task_id
        (target / "environment").mkdir(parents=True)
        (target / "tests").mkdir()
        for original, destination in (
            ("instruction.md", "instruction.md"),
            ("starter.py.txt", "starter.py"),
            ("task.toml", "task.toml"),
        ):
            shutil.copyfile(source / original, target / destination)
        (target / "tests/test.sh").write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            'echo "Training grading requires the protected native Harbor bridge." >&2\nexit 2\n'
        )
        metadata = {
            "schema": 1,
            "task_id": task_id,
            "entrypoint": entrypoint,
            "instruction_sha256": hashlib.sha256((target / "instruction.md").read_bytes()).hexdigest(),
            "starter_sha256": hashlib.sha256((target / "starter.py").read_bytes()).hexdigest(),
        }
        (target / "rlvr.json").write_text(json.dumps(metadata, indent=2) + "\n")
        manifest["tasks"][task_id] = {
            **metadata,
            "cases": [asdict(case) for case in cases(task_id)],
            "seed_offsets": SEED_OFFSETS,
            "checks": len(cases(task_id)) * len(SEED_OFFSETS),
        }
    manifest["generator_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest["files"] = {
        str(path.relative_to(output)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(output.rglob("*"))
        if path.is_file()
    }
    manifest["fingerprint"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    (output / "training-plan.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(stage_training_tasks(args.output), indent=2) + "\n")


if __name__ == "__main__":
    main()
