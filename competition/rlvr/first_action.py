"""Convert complete mini-swe episodes to exact first-action rows for unmodified Halo offline GRPO."""

import argparse
import copy
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from datasets import Dataset
from ruamel.yaml import YAML
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from competition.rlvr.mini_agent import MINI_VERSION, ActionSample, EpisodeBudget
from competition.rlvr.policy import MODEL as MODEL_ID
from competition.rlvr.policy import REVISION as MODEL_REVISION
from halo.data.turn_markers import resolve_eos_token_ids
from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints.data_setup import load_script_datasets
from halo.model_loading.tokenizer_setup import load_chat_template
from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
from scripts.training.grpo.offline import render_offline_grpo_row


@dataclass(frozen=True)
class EpisodeEvidence:
    episode: dict[str, Any]
    initial_messages: list[dict[str, Any]]
    source: str = ""
    episode_sha256: str = ""
    action_sha256: str = ""


def tokenizer_fingerprint(tokenizer) -> str:
    """Hash the fast tokenizer's stable encoding rules, special tokens and chat template."""
    if not tokenizer.is_fast:
        raise ValueError("Exact first-action evidence requires a fast tokenizer")
    backend = json.loads(tokenizer.backend_tokenizer.to_str())
    # Transformers changes these backend settings transiently while tokenizing each batch.
    backend.pop("padding", None)
    backend.pop("truncation", None)
    identity = {
        "schema": 1,
        "backend": backend,
        "special_tokens": tokenizer.special_tokens_map,
        "chat_template": tokenizer.chat_template,
        "padding_side": tokenizer.padding_side,
        "truncation_side": tokenizer.truncation_side,
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def load_episode(path: Path) -> EpisodeEvidence:
    """Read an episode and require its separately persisted first-action record to agree."""
    path = path.resolve()
    episode_bytes = path.read_bytes()
    episode = json.loads(episode_bytes)
    action_bytes = path.with_name("action-000.json").read_bytes()
    action = json.loads(action_bytes)
    if not episode.get("turns"):
        raise ValueError(f"Episode {path} has no sampled action")
    first = episode["turns"][0]
    for key in ActionSample.__dataclass_fields__:
        if action.get(key) != first.get(key):
            raise ValueError(f"Episode {path}: first-action {key} differs between evidence files")
    return EpisodeEvidence(
        episode,
        action["messages"],
        str(path),
        hashlib.sha256(episode_bytes).hexdigest(),
        hashlib.sha256(action_bytes).hexdigest(),
    )


def _initial_messages(messages: list[dict]) -> list[dict[str, str]]:
    if not isinstance(messages, list) or [message.get("role") for message in messages] != ["system", "user"]:
        raise ValueError("First-action prompts must contain exactly the initial system and user messages")
    if any(not isinstance(message.get("content"), str) or message.get("tool_calls") for message in messages):
        raise ValueError("First-action prompts must be text messages without tool calls")
    return [{"role": message["role"], "content": message["content"]} for message in messages]


def _validate_episode(evidence, tokenizer, recipe, fingerprint, eos_token_ids):
    episode = evidence.episode
    if episode.get("harness") != "mini-swe-agent" or episode.get("mini_version") != MINI_VERSION:
        raise ValueError(f"Only complete mini-swe-agent {MINI_VERSION} episode evidence is accepted")
    if not episode.get("turns") or not episode.get("exit_status"):
        raise ValueError("Episode evidence lacks sampled actions or its termination status")
    policy = episode["policy"]
    expected = {
        "model": recipe["model_name_or_path"],
        "revision": recipe["model_revision"],
        "tokenizer_sha256": fingerprint,
    }
    if any(policy.get(key) != value for key, value in expected.items()):
        raise ValueError("Episode model, revision or tokenizer/template identity differs from training")
    if policy.get("adapter"):
        raise ValueError("The fixed first-action corpus must come from the unadapted base policy")
    budget = EpisodeBudget(**episode["budget"])
    if budget.prompt_tokens != recipe["max_prompt_length"] or budget.action_tokens != recipe["max_completion_length"]:
        raise ValueError("Episode token budgets differ from the stock training caps")
    first = ActionSample(**episode["turns"][0])
    first.validate(budget, episode["seed"])
    vocabulary_size = len(tokenizer)
    if any(token >= vocabulary_size for token in first.prompt_ids + first.completion_ids):
        raise ValueError("Recorded action contains a token outside the tokenizer vocabulary")
    if first.finish_reason == "length" and len(first.completion_ids) != budget.action_tokens:
        raise ValueError("A length-stopped first action must fill the configured completion cap exactly")
    if first.finish_reason == "eos" and first.completion_ids[-1] not in eos_token_ids:
        raise ValueError("The sampled EOS is not one of Halo's resolved turn terminators")
    if first.text != tokenizer.decode(
        first.completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    ):
        raise ValueError("The recorded command text differs from the sampled action tokens")
    return first, _initial_messages(evidence.initial_messages)


def _tokenize_group(row, tokenizer, recipe, eos_token_ids, *, drop_degenerate):
    rendered = render_offline_grpo_row(copy.deepcopy(row), tokenizer, tools_field=None, reasoning_effort_field=None)
    return tokenize_offline_grpo_rows(
        {key: [value] for key, value in rendered.items()},
        [0],
        processing_class=tokenizer,
        max_prompt_length=recipe["max_prompt_length"],
        max_completion_length=recipe["max_completion_length"],
        advantage_method=recipe["advantage_method"],
        best_completion_emphasis=recipe["best_completion_emphasis"],
        eos_token_ids=eos_token_ids,
        drop_degenerate_groups=drop_degenerate,
    )


def build_first_action_group(episodes, rewards, tokenizer, recipe, *, eos_token_ids):
    """Return one stock group and its exact-token audit; never filter or retokenize episode evidence."""
    if len(episodes) < 2 or len(episodes) != len(rewards):
        raise ValueError("A complete reward group needs at least two episodes and one reward per episode")
    if any(type(reward) not in (int, float) or not math.isfinite(reward) for reward in rewards):
        raise ValueError("Every episode reward must be a finite number")
    if tokenizer.truncation_side != "right":
        raise ValueError("The first-action protocol requires right-side completion truncation")
    fingerprint = tokenizer_fingerprint(tokenizer)
    checked = [_validate_episode(episode, tokenizer, recipe, fingerprint, eos_token_ids) for episode in episodes]
    samples, prompts = zip(*checked, strict=True)
    first_policy = episodes[0].episode["policy"]
    first_budget = episodes[0].episode["budget"]
    if any(
        episode.episode["policy"] != first_policy or episode.episode["budget"] != first_budget for episode in episodes
    ):
        raise ValueError("Every episode in a group must use the same frozen policy and budgets")
    if len({episode.episode["seed"] for episode in episodes}) != len(episodes):
        raise ValueError("Episode seeds must be distinct within a reward group")
    if any(prompt != prompts[0] or sample.prompt_ids != samples[0].prompt_ids for sample, prompt in checked):
        raise ValueError("Every first action in a group must share exactly the same original prompt")
    completions = [
        [
            {
                "role": "assistant",
                "content": tokenizer.decode(
                    sample.completion_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                ),
                "sampled_completion": True,
            }
        ]
        for sample in samples
    ]
    row = {"prompt": prompts[0], "completions": completions, "rewards": [float(reward) for reward in rewards]}
    # Validate tied groups too, before Halo's configured preprocessing removes their zero signal.
    tokenized = _tokenize_group(row, tokenizer, recipe, eos_token_ids, drop_degenerate=False)
    for index, sample in enumerate(samples):
        if tokenized["prompt_input_ids"][index] != sample.prompt_ids:
            raise ValueError(f"Episode {index}: stock prompt tokens differ; headers or prompt truncation changed")
        if tokenized["completion_input_ids"][index] != sample.completion_ids:
            raise ValueError(
                f"Episode {index}: stock completion tokens differ; decoding, EOS or template suffix changed"
            )
    kept = _tokenize_group(row, tokenizer, recipe, eos_token_ids, drop_degenerate=recipe["drop_degenerate_groups"])
    return row, {
        "episodes": len(episodes),
        "retained_rows": len(kept["advantage"]),
        "first_action_tokens": [len(sample.completion_ids) for sample in samples],
        "full_episode_action_tokens": [
            sum(len(turn["completion_ids"]) for turn in episode.episode["turns"]) for episode in episodes
        ],
        "tokenizer_sha256": fingerprint,
        "stock_token_arrays_equal": True,
        "sources": [
            {
                "path": evidence.source,
                "episode_sha256": evidence.episode_sha256,
                "action_sha256": evidence.action_sha256,
            }
            for evidence in episodes
        ],
    }


def build_training_files(manifest_path, output, recipe, tokenizer, *, eos_token_ids):
    """Write a validated fixed corpus and full-corpus-accumulation recipe outside the checkout."""
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != 1 or manifest.get("split") != "train" or not manifest.get("groups"):
        raise ValueError("Expected a schema-1 training manifest with complete reward groups")
    if recipe["loss_type"] != "grpo" or recipe["per_device_train_batch_size"] != 1:
        raise ValueError("First-action training requires grpo loss and one episode per microbatch")
    output = output.resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Training data and checkpoints must be written outside the repository")
    rows, audits = [], []
    corpus_policy = corpus_budget = None
    used = set()
    for group in manifest["groups"]:
        if len(group["episodes"]) < 2:
            raise ValueError("A reward group must contain at least two episodes")
        episodes, rewards = [], []
        for entry in group["episodes"]:
            path = (manifest_path.parent / entry["path"]).resolve()
            if path in used:
                raise ValueError("An episode may appear only once in the fixed corpus")
            used.add(path)
            episodes.append(load_episode(path))
            rewards.append(entry["reward"])
        if corpus_policy is None:
            corpus_policy = episodes[0].episode["policy"]
            corpus_budget = episodes[0].episode["budget"]
        if any(
            episode.episode["policy"] != corpus_policy or episode.episode["budget"] != corpus_budget
            for episode in episodes
        ):
            raise ValueError("The fixed corpus must use one frozen policy identity and episode budget")
        row, audit = build_first_action_group(episodes, rewards, tokenizer, recipe, eos_token_ids=eos_token_ids)
        rows.append(row)
        audits.append({"task_id": group["task_id"], **audit})
    retained = sum(audit["retained_rows"] for audit in audits)
    if not retained:
        raise ValueError("No reward variance: Halo would retain no first-action training rows")
    output.mkdir(parents=True, exist_ok=False)
    dataset_path = output / "groups.jsonl"
    dataset_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    dataset_args = SimpleNamespace(
        dataset=[str(dataset_path)], test_size=None, dataset_ratio=None, tools_field=None, reasoning_effort_field=None
    )
    splits, presharded = load_script_datasets(
        dataset_args,
        ParallelismConfig(world_size=1, gpus_per_node=1, nvlink_domain_size=1),
        conversation_field="prompt",
    )
    loaded = splits["train"]
    if presharded:
        raise ValueError("The first-action corpus cannot be presharded")
    if not isinstance(loaded, Dataset) or len(loaded) != len(rows):
        raise ValueError("Stock loader changed the number of complete reward groups")
    for original, restored in zip(rows, loaded, strict=True):
        if restored != original:
            raise ValueError("Stock loader changed a reward group or its sampled-completion marker")
        if _tokenize_group(original, tokenizer, recipe, eos_token_ids, drop_degenerate=False) != _tokenize_group(
            restored, tokenizer, recipe, eos_token_ids, drop_degenerate=False
        ):
            raise ValueError("Stock-loader roundtrip changed the tokenized group")
    resolved = {
        **recipe,
        "dataset": [str(dataset_path)],
        "output_dir": str(output / "checkpoints"),
        "gradient_accumulation_steps": retained,
    }
    config_path = output / "training.yaml"
    with config_path.open("w") as stream:
        YAML().dump(resolved, stream)
    report = {
        "schema": 1,
        "method": "first-action-only-stock-offline-grpo",
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "retained_rows": retained,
        "groups": audits,
        "training_config": str(config_path),
    }
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def probe_stock_tokenization(tokenizer, recipe, *, original_template, eos_token_ids):
    """Validate synthetic boundary cases; this is not episode collection or a training result."""
    prompts = [
        [{"role": "system", "content": "Write CUDA."}, {"role": "user", "content": "Implement a reduction."}],
        [
            {"role": "system", "content": "Write CUDA."},
            {"role": "user", "content": "Implement a reduction."},
            {"role": "assistant", "content": "```bash\ncat submission.py\n```"},
            {"role": "user", "content": "Exit code: 0\ndef solve(x): pass"},
        ],
    ]
    template = tokenizer.chat_template
    live = [tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True) for prompt in prompts]
    try:
        tokenizer.chat_template = original_template
        reference = [
            tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True) for prompt in prompts
        ]
    finally:
        tokenizer.chat_template = template
    if live != reference:
        raise ValueError("Live mini-swe prompt rendering differs from the pinned model's original chat template")
    action_ids = [
        [*tokenizer.encode("```bash\necho ready\n```", add_special_tokens=False), tokenizer.eos_token_id],
        [*tokenizer.encode("malformed action", add_special_tokens=False), tokenizer.eos_token_id],
        tokenizer.encode("int value = 0;\n" * recipe["max_completion_length"], add_special_tokens=False)[
            : recipe["max_completion_length"]
        ],
    ]
    row = {
        "prompt": prompts[0],
        "completions": [
            [
                {
                    "role": "assistant",
                    "content": tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                    "sampled_completion": True,
                }
            ]
            for ids in action_ids
        ],
        "rewards": [1.0, 0.0, 0.5],
    }
    tokenized = _tokenize_group(row, tokenizer, recipe, eos_token_ids, drop_degenerate=False)
    expected_prompt = tokenizer.apply_chat_template(
        prompts[0], tokenize=True, add_generation_prompt=True, return_dict=False
    )
    if (
        tokenized["prompt_input_ids"] != [expected_prompt] * len(action_ids)
        or tokenized["completion_input_ids"] != action_ids
    ):
        raise ValueError("Pinned-tokenizer probe failed exact stock prompt/action identity")
    return {
        "kind": "synthetic_tokenizer_probe_not_task_training",
        "tokenizer_sha256": tokenizer_fingerprint(tokenizer),
        "live_template_matches_pinned_model": True,
        "stock_token_arrays_equal": True,
        "completion_lengths": [len(ids) for ids in action_ids],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--manifest", type=Path)
    operation.add_argument("--probe-tokenizer", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--recipe", type=Path, default=Path("examples/grpo/offline/qwen2/offline-grpo-qwen2.5-coder-cuda.yaml")
    )
    args = parser.parse_args()
    recipe = YAML(typ="safe").load(args.recipe)
    if recipe["model_name_or_path"] != MODEL_ID or recipe["model_revision"] != MODEL_REVISION:
        raise ValueError("The first-action recipe must retain the pinned Qwen2.5-Coder base")
    recipe["chat_template"] = str(Path(recipe["chat_template"]).resolve())
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    original_template = tokenizer.chat_template
    tokenizer.chat_template = load_chat_template(recipe["chat_template"])
    config = AutoConfig.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    generation = GenerationConfig.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    eos_token_ids = resolve_eos_token_ids(tokenizer, config, generation)
    if args.probe_tokenizer:
        report = probe_stock_tokenization(
            tokenizer, recipe, original_template=original_template, eos_token_ids=eos_token_ids
        )
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "tokenizer_probe.json").write_text(json.dumps(report, indent=2) + "\n")
    else:
        report = build_training_files(args.manifest, args.output, recipe, tokenizer, eos_token_ids=eos_token_ids)
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
