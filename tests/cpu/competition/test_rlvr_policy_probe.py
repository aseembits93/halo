"""The real-sampler diagnostic must expose token loss, including noncanonical BPE draws."""

from pathlib import Path

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from competition.rlvr.mini_agent import ActionSample
from competition.rlvr.policy_probe import audit_sample, token_difference


@pytest.fixture
def tokenizer():
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {
        token: index
        for index, token in enumerate([*alphabet, "ab", "<unk>", "<|im_start|>", "<|im_end|>", "<|endoftext|>"])
    }
    backend = Tokenizer(models.BPE(vocab, [("a", "b")], unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    template = Path(__file__).resolve().parents[3] / "competition/rlvr/qwen_action.jinja"
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>"],
        chat_template=template.read_text(),
    )


def sample_for(tokenizer, ids, reason="eos"):
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
    return messages, ActionSample(
        prompt,
        ids,
        tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False),
        73001,
        reason,
    )


def test_probe_accepts_exact_sampled_eos_without_adding_newline(tokenizer):
    ids = tokenizer.encode("ab", add_special_tokens=False) + [tokenizer.eos_token_id]
    messages, sample = sample_for(tokenizer, ids)
    audit = audit_sample(sample, messages, tokenizer, eos_token_ids=[tokenizer.eos_token_id])
    assert audit["suitable_for_strict_first_action"]
    assert audit["canonical_decoded_completion"] == "ab<|im_end|>"
    assert audit["stock_completion_ids"] == ids


def test_probe_records_noncanonical_sample_ids_without_repair(tokenizer):
    ids = [tokenizer.convert_tokens_to_ids(token) for token in ("a", "b", "<|im_end|>")]
    messages, sample = sample_for(tokenizer, ids)
    audit = audit_sample(sample, messages, tokenizer, eos_token_ids=[tokenizer.eos_token_id])
    assert not audit["suitable_for_strict_first_action"]
    assert sample.completion_ids == ids
    assert audit["canonical_decoded_completion"] == "ab<|im_end|>"
    assert audit["token_checks"]["decode_reencode"]["first_mismatch_position"] == 0
    assert audit["token_checks"]["decode_reencode"]["sampled_count"] == 3
    assert audit["token_checks"]["decode_reencode"]["retokenized_count"] == 2
    assert not audit["token_checks"]["stock_completion"]["equal"]


def test_probe_accepts_exact_length_cap_without_fabricating_eos(tokenizer):
    ids = tokenizer.encode("xxxx", add_special_tokens=False)
    messages, sample = sample_for(tokenizer, ids, "length")
    audit = audit_sample(sample, messages, tokenizer, eos_token_ids=[tokenizer.eos_token_id], action_cap=4)
    assert audit["suitable_for_strict_first_action"]
    assert audit["stock_completion_ids"] == ids
    assert audit["canonical_decoded_completion"] == "xxxx"


def test_probe_reports_suffix_insertions_and_deletions():
    inserted = token_difference([1], [1, 2])
    removed = token_difference([1, 2], [1])
    assert inserted["mismatch_count"] == removed["mismatch_count"] == 1
    assert inserted["mismatches"] == [{"position": 1, "sampled": None, "retokenized": 2}]
    assert removed["mismatches"] == [{"position": 1, "sampled": 2, "retokenized": None}]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
