"""Validate stock Halo training, optimizer resume and PEFT reload on synthetic diagnostic rows."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from ruamel.yaml import YAML
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from competition.rlvr.first_action import MODEL_ID, MODEL_REVISION
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model


def _launch(recipe: dict, path: Path) -> None:
    with path.open("w") as stream:
        YAML().dump(recipe, stream)
    subprocess.run([sys.executable, "scripts/training/grpo/offline.py", str(path)], check=True)


def _checkpoint_evidence(directory: Path, step: int) -> tuple[dict, dict]:
    checkpoint = directory / f"checkpoint-{step}"
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    if state["global_step"] != step:
        raise ValueError("Stock trainer did not reach the diagnostic step")
    norms = [row["grad_norm"] for row in state["log_history"] if "grad_norm" in row]
    if not norms or not all(math.isfinite(value) and value > 0 for value in norms):
        raise ValueError("Diagnostic training needs finite, nonzero adapter gradients")
    weights = load_file(checkpoint / "adapter_model.safetensors")
    if not weights or any(not torch.isfinite(value).all() for value in weights.values()):
        raise ValueError("Missing or non-finite saved adapters")
    if not any("lora_B" in name and torch.count_nonzero(value) > 0 for name, value in weights.items()):
        raise ValueError("The zero-initialized LoRA B tensors did not change")
    return {"step": step, "gradient_norms": norms, "adapter_tensors": len(weights)}, weights


def run(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    snapshot = snapshot_download(
        MODEL_ID,
        revision=MODEL_REVISION,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    original_template = tokenizer.chat_template
    tokenizer.chat_template = Path("competition/rlvr/qwen_action.jinja").read_text()
    prompt = [{"role": "system", "content": "Write one bash command."}, {"role": "user", "content": "Print hello."}]
    expected_prompt = tokenizer.apply_chat_template(
        prompt, chat_template=original_template, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    if (
        tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True, return_dict=False)
        != expected_prompt
    ):
        raise ValueError("The collection template changed the original Qwen prompt")
    row = {
        "prompt": prompt,
        "completions": [
            [{"role": "assistant", "content": text + tokenizer.eos_token, "sampled_completion": True}]
            for text in ("```bash\nprintf hello\n```", "```bash\nprintf wrong\n```")
        ],
        "rewards": [1.0, 0.0],
    }
    dataset = output / "synthetic-diagnostic.jsonl"
    dataset.write_text(json.dumps(row) + "\n")
    recipe = YAML(typ="safe").load(Path("examples/grpo/offline/qwen2/offline-grpo-qwen2.5-coder-cuda.yaml"))
    recipe.update(
        dataset=[str(dataset)],
        test_size=None,
        max_prompt_length=256,
        max_completion_length=128,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        max_steps=2,
        learning_rate=1e-5,
        lr_scheduler_type="constant",
        warmup_steps=0,
        logging_steps=1,
        save_strategy="steps",
        save_steps=1,
        save_only_model=False,
        save_total_limit=None,
        dataloader_num_workers=0,
        output_dir=str(output / "resumed"),
    )
    _launch(recipe, output / "initial.yaml")
    initial, before = _checkpoint_evidence(output / "resumed", 2)
    recipe.update(max_steps=3, resume_from_checkpoint=True)
    _launch(recipe, output / "resume.yaml")
    resumed, after = _checkpoint_evidence(output / "resumed", 3)
    changed = [name for name in before if not torch.equal(before[name], after[name])]
    if not changed:
        raise ValueError("Resumed Halo optimizer did not update adapters")
    recipe.update(output_dir=str(output / "uninterrupted"), resume_from_checkpoint=False)
    _launch(recipe, output / "uninterrupted.yaml")
    uninterrupted, expected = _checkpoint_evidence(output / "uninterrupted", 3)
    if after.keys() != expected.keys():
        raise ValueError("Resumed and uninterrupted checkpoints contain different adapters")
    differences = {name: (value.float() - expected[name].float()).abs().max().item() for name, value in after.items()}
    for name, value in after.items():
        torch.testing.assert_close(value, expected[name], atol=1e-5, rtol=1e-4, msg=f"Resume mismatch: {name}")
    configure_float32_matmul_precision()
    base = AutoModelForCausalLM.from_pretrained(
        snapshot, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    )
    finalize_loaded_model(base, snapshot)
    model = PeftModel.from_pretrained(base, output / "resumed/checkpoint-3", is_trainable=False).eval()
    ids = torch.tensor([expected_prompt], device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(ids, use_cache=False).logits[:, -1].float()
        if not torch.isfinite(logits).all():
            raise ValueError("Reloaded Halo adapter produced non-finite inference logits")
        loaded_logits = logits.cpu()
        with model.disable_adapter():
            base_logits = model(ids, use_cache=False).logits[:, -1].float().cpu()
    logit_change = (loaded_logits - base_logits).abs().max().item()
    if logit_change <= 0:
        raise ValueError("Reloaded adapters have no measured inference effect")
    report = {
        "kind": "synthetic_trainer_validation_not_task_training",
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "trainer": "halo.trainers.grpo.offline.trainer.OfflineGRPOTrainer",
        "initial": initial,
        "resumed": resumed,
        "uninterrupted": uninterrupted,
        "resume_max_adapter_difference": max(differences.values()),
        "changed_on_resumed_step": len(changed),
        "reloaded_max_logit_change": logit_change,
    }
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path(os.environ["RLVR_OUTPUT_DIR"]) / "stock-training-smoke"
    sys.stdout.write(json.dumps(run(output), indent=2) + "\n")


if __name__ == "__main__":
    main()
