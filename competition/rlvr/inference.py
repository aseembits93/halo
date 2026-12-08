"""One offline, pinned BF16 model query; process exit releases CUDA before tool execution."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

from competition.rlvr.first_action import tokenizer_fingerprint
from competition.rlvr.policy import (
    MODEL,
    REVISION,
    InferenceSettings,
    adapter_fingerprints,
    bounded_prompt,
    settings_fingerprint,
)
from halo.data.turn_markers import resolve_eos_token_ids
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model


def _load_identity(settings):
    snapshot = snapshot_download(MODEL, revision=REVISION, cache_dir=settings.cache_dir, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    template = Path(settings.template_path).read_text()
    tokenizer.chat_template = template
    model_config = AutoConfig.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    generation_config = GenerationConfig.from_pretrained(snapshot, local_files_only=True)
    eos = sorted(resolve_eos_token_ids(tokenizer, model_config, generation_config))
    if not eos or tokenizer.pad_token_id is None:
        raise ValueError("The pinned Qwen tokenizer needs explicit EOS and PAD identities")
    adapter_hashes = adapter_fingerprints(settings.adapter)
    if settings.adapter:
        adapter_config = json.loads((Path(settings.adapter) / "adapter_config.json").read_text())
        if (
            adapter_config.get("base_model_name_or_path") not in (MODEL, snapshot)
            or adapter_config.get("revision") not in (None, REVISION)
            or adapter_config.get("peft_type") != "LORA"
        ):
            raise ValueError("Adapter must be LoRA trained on the exact pinned base")
    identity = {
        "model": MODEL,
        "revision": REVISION,
        "precision": "bfloat16",
        "tokenizer_sha256": tokenizer_fingerprint(tokenizer),
        "template_sha256": hashlib.sha256(template.encode()).hexdigest(),
        "adapter": settings.adapter,
        "adapter_files_sha256": adapter_hashes,
        "eos_token_ids": eos,
        "pad_token_id": tokenizer.pad_token_id,
        "attention_implementation": "sdpa",
        "generation_autocast": "bfloat16",
        "settings_sha256": settings_fingerprint(settings),
    }
    return snapshot, tokenizer, model_config, identity


def run_request(request):
    settings = InferenceSettings(**request["settings"])
    snapshot, tokenizer, model_config, identity = _load_identity(settings)
    if request.get("expected_identity") is not None and request["expected_identity"] != identity:
        raise ValueError("Frozen policy identity differs from the tokenizer, template or adapter on disk")
    result = {"identity": identity, "settings_sha256": settings_fingerprint(settings)}
    if request["mode"] == "identity":
        return result
    if request["mode"] != "generate":
        raise ValueError("Unknown inference request mode")
    seed = request["seed"]
    if type(seed) is not int or seed < 0:
        raise ValueError("Generation seed must be a nonnegative integer")
    prompt, omitted = bounded_prompt(tokenizer, request["messages"], settings.max_prompt_tokens)
    if len(prompt) + settings.max_new_tokens > model_config.max_position_embeddings:
        raise ValueError("Prompt and completion budgets exceed the model context window")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Inference requires exactly one visible CUDA GPU")
    torch.cuda.set_device(0)
    configure_float32_matmul_precision()
    model = AutoModelForCausalLM.from_pretrained(
        snapshot,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        local_files_only=True,
        trust_remote_code=False,
    )
    finalize_loaded_model(model, weights_dir=snapshot)
    if settings.adapter:
        model = PeftModel.from_pretrained(model, settings.adapter, is_trainable=False, local_files_only=True)
    model.eval()
    eos = sorted(resolve_eos_token_ids(tokenizer, model.config, model.generation_config))
    if eos != identity["eos_token_ids"]:
        raise ValueError("Loaded model changed the resolved EOS set")
    set_seed(seed)
    inputs = torch.tensor([prompt], device="cuda", dtype=torch.long)
    generation = GenerationConfig(
        do_sample=True,
        temperature=settings.temperature,
        top_p=settings.top_p,
        top_k=settings.top_k,
        max_new_tokens=settings.max_new_tokens,
        eos_token_id=eos,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        num_beams=1,
        use_cache=True,
    )
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), generation_config=generation)
    if output[0, : len(prompt)].tolist() != prompt:
        raise ValueError("Generation changed the supplied prompt prefix")
    completion = output[0, len(prompt) :].tolist()
    if not completion or len(completion) > settings.max_new_tokens:
        raise ValueError("Generation returned an invalid completion length")
    reason = "eos" if completion[-1] in eos else "length"
    if reason == "length" and len(completion) != settings.max_new_tokens:
        raise ValueError("Generation stopped without EOS before its token budget")
    result.update(
        {
            "prompt_ids": prompt,
            "completion_ids": completion,
            "text": tokenizer.decode(completion, skip_special_tokens=True, clean_up_tokenization_spaces=False),
            "seed": seed,
            "finish_reason": reason,
            "omitted_exchanges": omitted,
            "generation_settings": asdict(settings),
            "device_name": torch.cuda.get_device_name(0),
        }
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Inference output must be a new artifact")
    result = run_request(json.loads(args.request.read_text()))
    temporary = args.output.with_suffix(".tmp")
    with temporary.open("x") as output:
        json.dump(result, output, ensure_ascii=False, allow_nan=False)
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
