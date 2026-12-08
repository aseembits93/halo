"""Generate two real first actions and audit stock Halo tokenization; never execute their text."""

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from itertools import zip_longest
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.constants import HF_HUB_CACHE
from transformers import AutoTokenizer

from competition.rlvr.first_action import tokenizer_fingerprint
from competition.rlvr.policy import SubprocessPolicy
from competition.rlvr.policy_config import MODEL, REVISION, InferenceSettings
from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
from scripts.training.grpo.offline import render_offline_grpo_row

SEEDS = (73001, 73002)
PROMPT_CAP = 8192
ACTION_CAP = 1024
MESSAGES = [
    {
        "role": "system",
        "content": (
            "You are a coding agent using mini-swe-agent. Every response must contain exactly one complete bash "
            "code block. Use noninteractive shell commands to edit /tmp/halo-agent-workspace/submission.py. "
            "Embed all CUDA source and bindings in that file. The environment has one NVIDIA H200 (SM90), "
            "CUDA 13.2, Python 3.12 and PyTorch 2.11. Python, nvcc and torch.utils.cpp_extension are installed. "
            "Network access is disabled."
        ),
    },
    {
        "role": "user",
        "content": (
            "Implement increment(x): x is a contiguous one-dimensional CUDA float32 tensor with between 0 and "
            "4096 elements, each a finite integer-valued float between -100 and 100. Return a fresh contiguous "
            "CUDA float32 tensor with the same shape and device, containing x[i] + 1 exactly. Do not modify x. "
            "Use a CUDA kernel through torch.utils.cpp_extension.load_inline; keep compilation cached. "
            "Write the implementation to /tmp/halo-agent-workspace/submission.py."
        ),
    },
]


def token_difference(expected: list[int], actual: list[int]) -> dict:
    """Keep every differing position, including inserted or missing suffix tokens."""
    differences = [
        {"position": index, "sampled": left, "retokenized": right}
        for index, (left, right) in enumerate(zip_longest(expected, actual))
        if left != right
    ]
    return {
        "equal": not differences,
        "sampled_count": len(expected),
        "retokenized_count": len(actual),
        "mismatch_count": len(differences),
        "first_mismatch_position": differences[0]["position"] if differences else None,
        "mismatches": differences,
    }


def audit_sample(sample, messages, tokenizer, *, eos_token_ids, prompt_cap=PROMPT_CAP, action_cap=ACTION_CAP):
    """Audit raw sampled IDs without modifying them or constructing an episode/reward record."""
    canonical = tokenizer.decode(sample.completion_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    row = {
        "prompt": copy.deepcopy(messages),
        "completions": [[{"role": "assistant", "content": canonical, "sampled_completion": True}]],
        # The stock tokenizer requires this column. This inert zero is not a verifier reward;
        # no task was run, no advantage is used, and this row is never a training dataset.
        "rewards": [0.0],
    }
    rendered = render_offline_grpo_row(row, tokenizer, tools_field=None, reasoning_effort_field=None)
    stock = tokenize_offline_grpo_rows(
        {key: [value] for key, value in rendered.items()},
        [0],
        processing_class=tokenizer,
        max_prompt_length=prompt_cap,
        max_completion_length=action_cap,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        eos_token_ids=frozenset(eos_token_ids),
        drop_degenerate_groups=False,
    )
    encoded = tokenizer.encode(canonical, add_special_tokens=False)
    stripped = tokenizer.decode(sample.completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    checks = {
        "decode_reencode": token_difference(sample.completion_ids, encoded),
        "stock_prompt": token_difference(sample.prompt_ids, stock["prompt_input_ids"][0]),
        "stock_completion": token_difference(sample.completion_ids, stock["completion_input_ids"][0]),
    }
    finish_valid = (
        bool(sample.completion_ids)
        and len(sample.completion_ids) <= action_cap
        and (
            (sample.finish_reason == "eos" and sample.completion_ids[-1] in eos_token_ids)
            or (sample.finish_reason == "length" and len(sample.completion_ids) == action_cap)
        )
    )
    return {
        "seed": sample.seed,
        "canonical_decoded_completion": canonical,
        "rendered_prompt": rendered["prompt"],
        "rendered_completion": rendered["completions"][0],
        "canonical_reencoded_ids": encoded,
        "stock_prompt_ids": stock["prompt_input_ids"][0],
        "stock_completion_ids": stock["completion_input_ids"][0],
        "token_checks": checks,
        "recorded_text_matches_decode": stripped == sample.text,
        "finish_reason_valid": finish_valid,
        "suitable_for_strict_first_action": all(check["equal"] for check in checks.values())
        and stripped == sample.text
        and finish_valid,
    }


def _write(path: Path, value: dict) -> None:
    with path.open("x") as destination:
        json.dump(value, destination, ensure_ascii=False, allow_nan=False, indent=2)
        destination.write("\n")


def run(output: Path, cache_dir: Path, *, query_timeout_seconds=600) -> dict:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    settings = InferenceSettings(
        cache_dir=str(cache_dir.resolve()), max_prompt_tokens=PROMPT_CAP, max_new_tokens=ACTION_CAP
    )
    report = {
        "schema": 1,
        "kind": "trusted_generation_token_diagnostic",
        "model": MODEL,
        "revision": REVISION,
        "seeds": list(SEEDS),
        "settings": asdict(settings),
        "messages": MESSAGES,
        "commands_executed": 0,
        "task_rewards_computed": False,
        "training_corpus_created": False,
        "samples": [],
        "status": "running",
    }
    _write(output / "request.json", report)
    try:
        snapshot = snapshot_download(
            MODEL,
            revision=REVISION,
            cache_dir=settings.cache_dir,
            token=False,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
        )
        report["snapshot"] = snapshot
        policy = SubprocessPolicy(settings, output / "policy")
        identity = policy.identify(time.monotonic() + 120)
        report["identity"] = identity
        if identity["precision"] != "bfloat16" or identity["adapter"] is not None:
            raise ValueError("The diagnostic requires the unadapted BF16 production policy")
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
        original_template = tokenizer.chat_template
        original_prompt = tokenizer.apply_chat_template(
            MESSAGES, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        tokenizer.chat_template = Path(settings.template_path).read_text()
        report["original_template_sha256"] = hashlib.sha256(original_template.encode()).hexdigest()
        if tokenizer_fingerprint(tokenizer) != identity["tokenizer_sha256"]:
            raise ValueError("Diagnostic tokenizer differs from the production worker")
        for seed in SEEDS:
            sample = policy(MESSAGES, seed, time.monotonic() + query_timeout_seconds)
            # Persist unmodified evidence before any potentially failing audit.
            _write(output / f"sample-{seed}.json", asdict(sample))
            audit = audit_sample(sample, MESSAGES, tokenizer, eos_token_ids=identity["eos_token_ids"])
            audit["original_qwen_prompt"] = token_difference(sample.prompt_ids, original_prompt)
            audit["suitable_for_strict_first_action"] &= audit["original_qwen_prompt"]["equal"]
            _write(output / f"audit-{seed}.json", audit)
            report["samples"].append(audit)
        report["suitable_for_strict_first_action"] = all(
            sample["suitable_for_strict_first_action"] for sample in report["samples"]
        )
        if not report["suitable_for_strict_first_action"]:
            report["status"] = "not_suitable_for_strict_first_action"
            raise ValueError("Real sampled tokens do not round-trip exactly; strict first-action corpus is refused")
        report["status"] = "passed"
    except BaseException as error:
        if report["status"] == "running":
            report["status"] = "diagnostic_error"
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        _write(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=Path(HF_HUB_CACHE))
    args = parser.parse_args()
    if args.output is None:
        if not os.environ.get("RLVR_OUTPUT_DIR"):
            parser.error("Set RLVR_OUTPUT_DIR or supply --output")
        args.output = Path(os.environ["RLVR_OUTPUT_DIR"]) / "policy-probe"
    report = run(args.output, args.cache_dir)
    sys.stdout.write(
        json.dumps({"status": report["status"], "seeds": report["seeds"], "output": str(args.output)}) + "\n"
    )


if __name__ == "__main__":
    main()
