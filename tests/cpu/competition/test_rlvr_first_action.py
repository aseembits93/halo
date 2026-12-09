"""Exact first-action targets through the unmodified Halo render, tokenization and dataset paths."""

import copy
import json
from dataclasses import asdict
from pathlib import Path

import pytest
from ruamel.yaml import YAML
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from competition.rlvr.first_action import (
    EpisodeEvidence,
    build_first_action_group,
    build_training_files,
    load_episode,
    tokenizer_fingerprint,
)
from competition.rlvr.mini_agent import MINI_VERSION, ActionSample, EpisodeBudget
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments

REPO_ROOT = Path(__file__).resolve().parents[3]
TEMPLATE = REPO_ROOT / "competition/rlvr/qwen_action.jinja"
RECIPE = REPO_ROOT / "examples/grpo/offline/qwen2/offline-grpo-qwen2.5-coder-cuda.yaml"


@pytest.fixture
def tokenizer():
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {
        token: index for index, token in enumerate([*alphabet, "<unk>", "<|im_start|>", "<|im_end|>", "<|endoftext|>"])
    }
    backend = Tokenizer(models.BPE(vocab, [], unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>"],
        chat_template=TEMPLATE.read_text(),
    )


@pytest.fixture
def recipe():
    return {
        "model_name_or_path": "local-test-model",
        "model_revision": "local-test-revision",
        "max_prompt_length": 512,
        "max_completion_length": 64,
        "advantage_method": "z_norm",
        "best_completion_emphasis": 0.0,
        "drop_degenerate_groups": True,
        "loss_type": "grpo",
        "per_device_train_batch_size": 1,
    }


def build_episode(tokenizer, recipe, seed, *, text="```bash\necho hello\n```", finish_reason="eos", later_tokens=0):
    messages = [{"role": "system", "content": "Write CUDA."}, {"role": "user", "content": "Task {{ literal }}."}]
    prompt_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
    ids = tokenizer.encode(text, add_special_tokens=False)
    if finish_reason == "eos":
        ids.append(tokenizer.eos_token_id)
    sample = ActionSample(
        prompt_ids,
        ids,
        tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False),
        seed,
        finish_reason,
    )
    turns = [asdict(sample)]
    if later_tokens:
        turns.append({"completion_ids": [1] * later_tokens, "text": "later action, excluded"})
    return EpisodeEvidence(
        {
            "harness": "mini-swe-agent",
            "mini_version": MINI_VERSION,
            "policy": {
                "model": recipe["model_name_or_path"],
                "revision": recipe["model_revision"],
                "tokenizer_sha256": tokenizer_fingerprint(tokenizer),
                "precision": "bfloat16",
                "adapter": None,
            },
            "budget": asdict(
                EpisodeBudget(prompt_tokens=recipe["max_prompt_length"], action_tokens=recipe["max_completion_length"])
            ),
            "seed": seed,
            "exit_status": "LimitsExceeded",
            "turns": turns,
        },
        messages,
    )


def build_group(episodes, rewards, tokenizer, recipe):
    return build_first_action_group(
        episodes, rewards, tokenizer, recipe, eos_token_ids=frozenset({tokenizer.eos_token_id})
    )


def write_episode(directory, evidence):
    directory.mkdir()
    path = directory / "episode.json"
    path.write_text(json.dumps(evidence.episode))
    (directory / "action-000.json").write_text(
        json.dumps({**evidence.episode["turns"][0], "messages": evidence.initial_messages})
    )
    return path


def test_stock_mapping_keeps_first_tokens_only_including_malformed_actions(tokenizer, recipe):
    episodes = [
        build_episode(tokenizer, recipe, 1, later_tokens=100),
        build_episode(tokenizer, recipe, 2, text="no action here", later_tokens=2),
    ]
    row, audit = build_group(episodes, [0.8, 0.2], tokenizer, recipe)
    assert set(row) == {"prompt", "completions", "rewards"}
    assert row["rewards"] == [0.8, 0.2]
    assert row["completions"][1][0]["content"] == "no action here<|im_end|>"
    assert audit["retained_rows"] == 2
    assert audit["stock_token_arrays_equal"] is True
    assert audit["full_episode_action_tokens"][0] == audit["first_action_tokens"][0] + 100
    assert "later action" not in json.dumps(row)


def test_live_qwen_context_header_and_historical_assistant_closure(tokenizer):
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "observation"},
    ]
    expected = "<|im_start|>system\ns<|im_end|>\n<|im_start|>user\nu<|im_end|>\n<|im_start|>assistant\na<|im_end|>\n<|im_start|>user\nobservation<|im_end|>\n<|im_start|>assistant\n"
    assert tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) == expected
    assert tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False) == expected


def test_capped_first_action_gets_no_unsampled_eos(tokenizer, recipe):
    episodes = [build_episode(tokenizer, recipe, seed, text="x" * 64, finish_reason="length") for seed in (1, 2)]
    row, audit = build_group(episodes, [1.0, 0.0], tokenizer, recipe)
    assert all(completion[0]["content"] == "x" * 64 for completion in row["completions"])
    assert audit["first_action_tokens"] == [64, 64]
    assert audit["stock_token_arrays_equal"]


def test_vocabulary_size_is_read_once_per_episode(tokenizer, recipe, monkeypatch):
    episodes = [build_episode(tokenizer, recipe, seed, text="x" * 64, finish_reason="length") for seed in (1, 2)]
    recorded = copy.deepcopy(episodes)
    original_len = type(tokenizer).__len__
    calls = []

    def counted_len(instance):
        calls.append(instance)
        return original_len(instance)

    monkeypatch.setattr(type(tokenizer), "__len__", counted_len)
    row, audit = build_group(episodes, [0.8, 0.0], tokenizer, recipe)
    assert calls == [tokenizer] * len(episodes)
    assert row["rewards"] == [0.8, 0.0]
    assert audit["stock_token_arrays_equal"] is True
    assert episodes == recorded


def test_out_of_vocabulary_prompt_and_completion_tokens_are_refused(tokenizer, recipe, subtests):
    invalid_token = len(tokenizer)
    for column in ("prompt_ids", "completion_ids"):
        with subtests.test(column=column):
            episodes = [build_episode(tokenizer, recipe, seed) for seed in (1, 2)]
            episodes[1].episode["turns"][0][column][-1] = invalid_token
            recorded = copy.deepcopy(episodes)
            with pytest.raises(ValueError, match="outside the tokenizer vocabulary"):
                build_group(episodes, [1.0, 0.0], tokenizer, recipe)
            assert episodes == recorded


def test_short_length_stop_is_refused(tokenizer, recipe):
    episodes = [
        build_episode(tokenizer, recipe, 1, text="short", finish_reason="length"),
        build_episode(tokenizer, recipe, 2),
    ]
    with pytest.raises(ValueError, match="fill.*cap"):
        build_group(episodes, [1, 0], tokenizer, recipe)


@pytest.mark.parametrize("mutation", ["prompt", "identity", "command", "cap"])
def test_sample_identity_context_and_budget_mismatch_is_refused(tokenizer, recipe, mutation):
    episodes = [build_episode(tokenizer, recipe, 1), build_episode(tokenizer, recipe, 2)]
    episode = episodes[1].episode
    if mutation == "prompt":
        episode["turns"][0]["prompt_ids"][0] = 0
    elif mutation == "identity":
        episode["policy"]["revision"] = "another-revision"
    elif mutation == "command":
        episode["turns"][0]["text"] = "a different executed command"
    else:
        episode["budget"]["action_tokens"] = 65
    with pytest.raises(ValueError):
        build_group(episodes, [1, 0], tokenizer, recipe)


@pytest.mark.parametrize("suffix", ["\n", "<|im_end|>"])
def test_template_suffix_cannot_create_unsampled_targets(tokenizer, recipe, suffix):
    episodes = [build_episode(tokenizer, recipe, 1), build_episode(tokenizer, recipe, 2)]
    tokenizer.chat_template = tokenizer.chat_template.replace(
        "{%- if message.get('sampled_completion', false) %}",
        "{%- if message.get('sampled_completion', false) %}{{ " + repr(suffix) + " }}",
    )
    for evidence in episodes:
        evidence.episode["policy"]["tokenizer_sha256"] = tokenizer_fingerprint(tokenizer)
    with pytest.raises(ValueError, match="completion tokens differ"):
        build_group(episodes, [1, 0], tokenizer, recipe)


def test_missing_assistant_header_cannot_enter_training_targets(tokenizer, recipe):
    episodes = [build_episode(tokenizer, recipe, 1), build_episode(tokenizer, recipe, 2)]
    tokenizer.chat_template = tokenizer.chat_template.replace(
        "messages[-1]['role'] == 'user' or add_generation_prompt", "add_generation_prompt"
    )
    for evidence in episodes:
        evidence.episode["policy"]["tokenizer_sha256"] = tokenizer_fingerprint(tokenizer)
    with pytest.raises(ValueError, match="prompt tokens differ"):
        build_group(episodes, [1, 0], tokenizer, recipe)


def test_nonroundtripping_sample_is_refused_without_repair(tokenizer, recipe):
    episodes = [build_episode(tokenizer, recipe, 1), build_episode(tokenizer, recipe, 2)]
    first = episodes[0].episode["turns"][0]
    # One byte of a multibyte UTF-8 sequence decodes as replacement text, which cannot re-encode to that byte.
    first["completion_ids"] = [tokenizer.convert_tokens_to_ids("Ã"), tokenizer.eos_token_id]
    first["text"] = tokenizer.decode(
        first["completion_ids"], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    recorded = copy.deepcopy(first["completion_ids"])
    with pytest.raises(ValueError, match="completion tokens differ"):
        build_group(episodes, [1, 0], tokenizer, recipe)
    assert first["completion_ids"] == recorded


def test_tokenizer_fingerprint_ignores_transient_backend_truncation(tokenizer):
    before = tokenizer_fingerprint(tokenizer)
    tokenizer("some longer text", truncation=True, max_length=3, padding="max_length")
    assert tokenizer_fingerprint(tokenizer) == before


def test_evidence_files_must_agree(tokenizer, recipe, tmp_path):
    path = write_episode(tmp_path / "episode", build_episode(tokenizer, recipe, 1))
    assert load_episode(path).episode_sha256
    record = json.loads(path.read_text())
    record["turns"][0]["seed"] = 99
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="first-action seed differs"):
        load_episode(path)


def test_stock_jsonl_reload_and_accumulation_exclude_whole_tied_groups(tokenizer, recipe, tmp_path):
    paths = [write_episode(tmp_path / str(seed), build_episode(tokenizer, recipe, seed)) for seed in range(4)]
    manifest = {
        "schema": 1,
        "split": "train",
        "groups": [
            {
                "task_id": "varying",
                "episodes": [{"path": str(paths[0]), "reward": 1}, {"path": str(paths[1]), "reward": 0}],
            },
            {
                "task_id": "tied",
                "episodes": [{"path": str(paths[2]), "reward": 0}, {"path": str(paths[3]), "reward": 0}],
            },
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    output = tmp_path / "prepared"
    report = build_training_files(
        manifest_path, output, recipe, tokenizer, eos_token_ids=frozenset({tokenizer.eos_token_id})
    )
    resolved = YAML(typ="safe").load(output / "training.yaml")
    assert report["retained_rows"] == resolved["gradient_accumulation_steps"] == 2
    assert len((output / "groups.jsonl").read_text().splitlines()) == 2
    assert [group["retained_rows"] for group in report["groups"]] == [2, 0]


def test_generated_recipe_parses_with_stock_entrypoint_arguments(tokenizer, tmp_path):
    recipe = YAML(typ="safe").load(RECIPE)
    recipe.update(max_prompt_length=512, max_completion_length=64, chat_template=str(TEMPLATE))
    paths = [write_episode(tmp_path / str(seed), build_episode(tokenizer, recipe, seed)) for seed in (1, 2)]
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema": 1,
                "split": "train",
                "groups": [
                    {
                        "task_id": "parser-contract",
                        "episodes": [
                            {"path": str(path), "reward": reward} for path, reward in zip(paths, [1, 0], strict=True)
                        ],
                    }
                ],
            }
        )
    )
    output = tmp_path / "prepared"
    build_training_files(manifest_path, output, recipe, tokenizer, eos_token_ids=frozenset({tokenizer.eos_token_id}))
    generated = YAML(typ="safe").load(output / "training.yaml")
    assert generated["bf16"] is True
    # These are the same hardware-only overrides used by Halo's own CPU recipe-parse tests.
    values = {**generated, "use_cpu": True, "bf16": False}
    parser = HaloArgumentParser((OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments))
    script, training, model, parallel = parser.parse_dict(values)
    assert script.dataset == [str(output / "groups.jsonl")]
    assert script.test_size is None
    assert script.chat_template == str(TEMPLATE) and script.force_chat_template
    assert training.output_dir == str(output / "checkpoints")
    assert (training.max_prompt_length, training.max_completion_length) == (512, 64)
    assert training.gradient_accumulation_steps == 2
    assert training.per_device_train_batch_size == 1 and training.dataloader_drop_last
    assert training.loss_type == "grpo" and training.policy_gradient_formulation == "reinforce"
    assert training.kl_beta == 0.02 and training.min_log_prob is None
    assert training.drop_degenerate_groups and training.report_to == []
    assert model.model_name_or_path == recipe["model_name_or_path"]
    assert model.model_revision == recipe["model_revision"]
    assert model.use_peft and model.lora_r == 8
    assert model.lora_target_modules == ["q_proj", "v_proj"]
    assert parallel.tensor_parallel_size == parallel.context_parallel_size == parallel.pipeline_parallel_size == 1


@pytest.mark.parametrize("rewards", [[float("nan"), 0], [True, 0], [1]])
def test_invalid_reward_groups_are_refused(tokenizer, recipe, rewards):
    with pytest.raises(ValueError):
        build_group(
            [build_episode(tokenizer, recipe, 1), build_episode(tokenizer, recipe, 2)], rewards, tokenizer, recipe
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
