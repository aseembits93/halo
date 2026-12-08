"""Run the existing exact-token converter and stock Halo trainer on one complete fixed corpus."""

import argparse
import contextlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
from ruamel.yaml import YAML

from competition.rlvr import inference
from competition.rlvr.collection import _digest, _write
from competition.rlvr.episode_worker import cleanup_on_termination
from competition.rlvr.grading import _read_regular
from competition.rlvr.model_cache import pinned_snapshot
from competition.rlvr.policy import SubprocessPolicy, adapter_fingerprints
from competition.rlvr.policy_config import MODEL, REVISION, InferenceSettings, clean_environment
from competition.rlvr.training_smoke import _checkpoint_evidence

ROOT = Path(__file__).resolve().parents[2]
FINAL_STEP = 3
RELOAD_SEED = 81001
RELOAD_MESSAGES = [
    {"role": "system", "content": "Respond briefly."},
    {"role": "user", "content": "Write a bash command that prints hello."},
]


def _inside(root, name):
    path = root / name
    if Path(name).is_absolute() or path.is_symlink() or not path.resolve().is_relative_to(root) or not path.is_file():
        raise ValueError("Corpus evidence must identify a regular file inside the complete collection")
    return path


def validate_collection(directory):
    directory = Path(directory)
    if (directory / "incomplete.json").exists():
        raise ValueError("An incomplete collection cannot enter training")
    completed = json.loads(_read_regular(directory / "completed.json", 65536))
    if (
        completed.get("schema") != 1
        or completed.get("status") != "complete"
        or completed.get("training_performed") is not False
    ):
        raise ValueError("Require a complete, untrained collection")
    for name in ("manifest", "plan", "evidence"):
        if _digest(directory / f"{name}.json") != completed.get(f"{name}_sha256"):
            raise ValueError(f"Completed collection {name} digest changed")
    manifest = json.loads((directory / "manifest.json").read_text())
    plan = json.loads((directory / "plan.json").read_text())
    evidence = json.loads((directory / "evidence.json").read_text())
    if (
        manifest.get("schema") != 1
        or manifest.get("split") != "train"
        or evidence["plan_sha256"] != completed["plan_sha256"]
    ):
        raise ValueError("Collection has inconsistent training provenance")
    entries = evidence["episodes"]
    planned = [
        (group["task_id"], seed, group["input_seed"]) for group in plan["config"]["groups"] for seed in group["seeds"]
    ]
    if completed.get("episodes") != len(planned) or len(entries) != len(planned):
        raise ValueError("Training needs every preplanned episode")
    expected_groups, offset = [], 0
    for group in plan["config"]["groups"]:
        selected = entries[offset : offset + len(group["seeds"])]
        expected_groups.append(
            {
                "task_id": group["task_id"],
                "episodes": [{"path": row["path"], "reward": row["reward"]} for row in selected],
            }
        )
        offset += len(selected)
    if manifest["groups"] != expected_groups or completed.get("groups") != len(expected_groups):
        raise ValueError("Corpus groups differ from the full preplanned collection")
    for row, expected in zip(entries, planned, strict=True):
        if (row["task_id"], row["seed"], row["input_seed"]) != expected or row.get("has_first_action") is not True:
            raise ValueError("Changed episode identity or missing first action in corpus")
        if row["path"] not in row["files"]:
            raise ValueError("Episode has no bound action-record digest")
        for name, digest in row["files"].items():
            if _digest(_inside(directory, name)) != digest:
                raise ValueError("Collection episode, capture or grading evidence changed")
    return completed, plan


def validate_recipe(recipe, collection_plan):
    required = {
        "model_name_or_path": MODEL,
        "model_revision": REVISION,
        "num_train_epochs": 3.0,
        "per_device_train_batch_size": 1,
        "loss_type": "grpo",
        "policy_gradient_formulation": "reinforce",
        "advantage_method": "z_norm",
        "use_peft": True,
        "bf16": True,
        "attn_implementation": "sdpa",
        "force_chat_template": True,
        "drop_degenerate_groups": True,
        "eval_strategy": "no",
        "generate_eval_examples": False,
        "save_strategy": "steps",
        "save_steps": 1,
        "save_only_model": False,
        "logging_steps": 1,
        "logging_nan_inf_filter": False,
        "report_to": "none",
    }
    if any(recipe.get(key) != value for key, value in required.items()):
        raise ValueError("Recipe must retain the predeclared three-epoch stock first-action GRPO method")
    forbidden = {
        "resume_from_checkpoint": (None, False),
        "max_steps": (None, -1),
        "load_best_model_at_end": (None, False),
        "test_size": (None,),
        "dataset_ratio": (None,),
        "load_in_4bit": (None, False),
        "load_in_8bit": (None, False),
    }
    if any(recipe.get(key) not in allowed for key, allowed in forbidden.items()):
        raise ValueError(
            "No resume, step override, evaluation selection, corpus subsampling, or quantization is allowed"
        )
    if recipe.get("dataset") != [] or recipe.get("output_dir") is not None:
        raise ValueError("Converter must fill the dataset and output paths from this complete collection")
    if recipe.get("save_total_limit") is not None and recipe["save_total_limit"] < FINAL_STEP:
        raise ValueError("Retain all three predeclared checkpoints as training evidence")
    budget = collection_plan["config"]["budget"]
    if (
        recipe["max_prompt_length"] != budget["prompt_tokens"]
        or recipe["max_completion_length"] != budget["action_tokens"]
    ):
        raise ValueError("Training token caps must exactly match the collected actions")
    template = Path(recipe["chat_template"])
    template = template if template.is_absolute() else ROOT / template
    if _digest(template) != collection_plan["identity"]["template_sha256"]:
        raise ValueError("Training chat template differs from the frozen collection")


def validate_resolved(predeclared, resolved, audit, prepared):
    retained = audit.get("retained_rows")
    if type(retained) is not int or retained < 2:
        raise ValueError("At least one complete nondegenerate reward group must survive stock preprocessing")
    expected = {
        **predeclared,
        "dataset": [str(prepared / "groups.jsonl")],
        "output_dir": str(prepared / "checkpoints"),
        "gradient_accumulation_steps": retained,
        "chat_template": str((ROOT / predeclared["chat_template"]).resolve()),
    }
    if resolved != expected or audit["dataset_sha256"] != _digest(prepared / "groups.jsonl"):
        raise ValueError("Resolved stock recipe/dataset differs from the exact converter and full-corpus accumulation")
    if any(not group.get("stock_token_arrays_equal") for group in audit["groups"]):
        raise ValueError("Every collected sample must pass the stock exact-token audit")
    return {
        "epochs": 3,
        "updates_per_epoch": 1,
        "final_step": FINAL_STEP,
        "retained_rows": retained,
        "selection": "final predeclared checkpoint; no evaluation feedback",
    }


def checkpoint_evidence(directory):
    names = {path.name for path in directory.glob("checkpoint-*") if path.is_dir()}
    if names != {f"checkpoint-{step}" for step in range(1, FINAL_STEP + 1)}:
        raise ValueError("The fixed three-epoch run must finish and retain exactly checkpoints 1, 2 and 3")
    first, before = _checkpoint_evidence(directory, 1)
    final, after = _checkpoint_evidence(directory, FINAL_STEP)
    state = json.loads((directory / f"checkpoint-{FINAL_STEP}/trainer_state.json").read_text())
    if state.get("max_steps") != FINAL_STEP or not math.isclose(state.get("epoch", -1), 3.0):
        raise ValueError("Stock trainer did not complete the frozen full-corpus three-epoch schedule")
    logged = [row for row in state["log_history"] if "grad_norm" in row]
    if [row.get("step") for row in logged] != [1, 2, 3]:
        raise ValueError("Need one actual finite nonzero gradient norm per planned optimizer step")
    adapter = directory / f"checkpoint-{FINAL_STEP}"
    config = json.loads((adapter / "adapter_config.json").read_text())
    if config.get("peft_type") != "LORA" or config.get("init_lora_weights") is not True:
        raise ValueError("Nonzero LoRA B evidence requires the declared standard zero-B initialization")
    if before.keys() != after.keys():
        raise ValueError("Adapter tensor inventory changed during the fixed training run")
    changed = [name for name in before if not torch.equal(before[name], after[name])]
    if not changed:
        raise ValueError("Stock optimizer produced no adapter updates after its first checkpoint")
    inventory = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError("Checkpoint artifacts must not contain symlinks")
        if path.is_file():
            inventory[path.relative_to(directory).as_posix()] = {"bytes": path.stat().st_size, "sha256": _digest(path)}
    return {
        "first": first,
        "final": final,
        "changed_tensors_after_first_step": changed,
        "trainer_state": state,
        "checkpoint_files": inventory,
        "selected_adapter": str(adapter),
    }


def _stop(process):
    if process.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=45)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def _launch(command, output, phase, environment, timeout):
    record = {"command": command, "cwd": str(ROOT), "timeout_seconds": timeout, "phase": phase}
    _write(output / f"{phase}-command.json", record)
    with (output / f"{phase}.log").open("xb") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=timeout)
        finally:
            _stop(process)
    _write(output / f"{phase}-status.json", {"exit_code": code})
    if code:
        raise RuntimeError(f"{phase} exited {code}; preserve its log and any incomplete checkpoints")


def verify_reload(request):
    """One read-only forward using production identity, loaders, precision and finalization."""
    settings = InferenceSettings(**request["settings"])
    snapshot, tokenizer, _, identity = inference._load_identity(settings)
    if identity != request["identity"] or settings.adapter is None:
        raise ValueError("Reload probe adapter differs from the final selected production policy")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Adapter reload requires exactly one visible GPU")
    inference.configure_float32_matmul_precision()
    model = inference.AutoModelForCausalLM.from_pretrained(
        snapshot,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        local_files_only=True,
        trust_remote_code=False,
    )
    inference.finalize_loaded_model(model, weights_dir=snapshot)
    model = inference.PeftModel.from_pretrained(
        model, settings.adapter, is_trainable=False, local_files_only=True
    ).eval()
    ids = tokenizer.apply_chat_template(RELOAD_MESSAGES, tokenize=True, add_generation_prompt=True, return_dict=False)
    inputs = torch.tensor([ids], dtype=torch.long, device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        adapted = model(inputs, attention_mask=torch.ones_like(inputs), use_cache=False).logits[:, -1].float()
        with model.disable_adapter():
            base = model(inputs, attention_mask=torch.ones_like(inputs), use_cache=False).logits[:, -1].float()
    if not torch.isfinite(adapted).all() or not torch.isfinite(base).all():
        raise ValueError("Reloaded adapter or base produced non-finite forward logits")
    return {
        "identity": identity,
        "finite_logits": True,
        "vocabulary_size": adapted.shape[-1],
        "adapter_vs_disabled_max_logit_difference": (adapted - base).abs().max().item(),
        "prompt_ids": ids,
    }


def run(config):
    keys = {"schema", "collection_directory", "recipe", "cache_dir", "output_directory", "timeout_seconds"}
    if set(config) != keys or type(config["schema"]) is not int or config["schema"] != 1:
        raise ValueError("Expected the complete schema-1 stock training-runner configuration")
    if type(config["timeout_seconds"]) is not int or config["timeout_seconds"] < 1:
        raise ValueError("Declare a positive timeout within the outer job's reserved runtime")
    paths = {name: Path(config[name]) for name in keys - {"schema", "timeout_seconds"}}
    if any(not path.is_absolute() or path != path.resolve() for path in paths.values()):
        raise ValueError("Training runner paths must be canonical and absolute")
    output, corpus, recipe_path = (paths[name] for name in ("output_directory", "collection_directory", "recipe"))
    if (
        output.exists()
        or output.is_relative_to(ROOT)
        or output.is_relative_to(corpus)
        or corpus.is_relative_to(output)
    ):
        raise ValueError("Use a new training output outside the repository and complete collection")
    completed, collection_plan = validate_collection(corpus)
    recipe = YAML(typ="safe").load(recipe_path)
    validate_recipe(recipe, collection_plan)
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    deadline = time.monotonic() + config["timeout_seconds"]
    phase = "preflight"
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Stock corpus training requires exactly one visible CUDA GPU")
        settings = InferenceSettings(cache_dir=str(paths["cache_dir"]), max_new_tokens=64)
        pinned_snapshot(settings.cache_dir, local_files_only=False)
        home = output / "worker-home"
        home.mkdir(mode=0o700)
        environment = {
            **clean_environment(settings, home),
            "PYTHONPATH": str(ROOT),
            "HF_DATASETS_CACHE": str(output / "datasets-cache"),
        }
        frozen_recipe = output / "predeclared.yaml"
        frozen_recipe.write_bytes(recipe_path.read_bytes())
        _write(
            output / "plan.json",
            {
                "config": config,
                "collection": completed,
                "recipe_sha256": _digest(frozen_recipe),
                "final_step": FINAL_STEP,
                "reload_seed": RELOAD_SEED,
                "reload_messages": RELOAD_MESSAGES,
                "converter_sha256": _digest(ROOT / "competition/rlvr/first_action.py"),
                "stock_entrypoint_sha256": _digest(ROOT / "scripts/training/grpo/offline.py"),
            },
        )
        prepared = output / "prepared"

        def remaining():
            seconds = deadline - time.monotonic()
            if seconds <= 0:
                raise TimeoutError("Training runner exhausted its predeclared outer-job allowance")
            return seconds

        phase = "convert"
        _launch(
            [
                sys.executable,
                "-m",
                "competition.rlvr.first_action",
                "--manifest",
                str(corpus / "manifest.json"),
                "--recipe",
                str(frozen_recipe),
                "--output",
                str(prepared),
            ],
            output,
            phase,
            environment,
            remaining(),
        )
        audit = json.loads((prepared / "validation.json").read_text())
        if audit["manifest_sha256"] != completed["manifest_sha256"]:
            raise ValueError("Converter read a different corpus manifest")
        resolved = YAML(typ="safe").load(prepared / "training.yaml")
        selection = validate_resolved(recipe, resolved, audit, prepared)
        _write(output / "selection-plan.json", selection)
        phase = "train"
        _launch(
            [sys.executable, "scripts/training/grpo/offline.py", str(prepared / "training.yaml")],
            output,
            phase,
            environment,
            remaining(),
        )
        evidence = checkpoint_evidence(prepared / "checkpoints")
        _write(output / "trainer-evidence.json", evidence)
        phase = "reload"
        settings = InferenceSettings(
            cache_dir=settings.cache_dir, adapter=evidence["selected_adapter"], max_new_tokens=64
        )
        policy = SubprocessPolicy(settings, output / "production-policy")
        identity = policy.identify(time.monotonic() + min(120, remaining()))
        request = output / "reload-request.json"
        _write(request, {"settings": asdict(settings), "identity": identity})
        _launch(
            [
                sys.executable,
                "-m",
                "competition.rlvr.train_corpus",
                "--verify-reload",
                str(request),
                "--reload-output",
                str(output / "reload.json"),
            ],
            output,
            phase,
            environment,
            remaining(),
        )
        reload = json.loads((output / "reload.json").read_text())
        if reload.get("identity") != identity or reload.get("finite_logits") is not True:
            raise ValueError("Final adapter failed the finite production-loader forward check")
        sample = policy(RELOAD_MESSAGES, RELOAD_SEED, time.monotonic() + remaining())
        _write(output / "production-sample.json", asdict(sample))
        validate_collection(corpus)
        result = {
            "schema": 1,
            "status": "complete",
            "trainer": "halo.trainers.grpo.offline.trainer.OfflineGRPOTrainer",
            "selected_adapter": evidence["selected_adapter"],
            "adapter_files_sha256": adapter_fingerprints(settings.adapter),
            "selection": selection,
            "manifest_sha256": completed["manifest_sha256"],
            "dataset_sha256": _digest(prepared / "groups.jsonl"),
            "resolved_recipe_sha256": _digest(prepared / "training.yaml"),
            "trainer_evidence_sha256": _digest(output / "trainer-evidence.json"),
            "reload": reload,
            "production_sample_sha256": _digest(output / "production-sample.json"),
            "task_evaluation_performed": False,
        }
        _write(output / "completed.json", result)
        return result
    except BaseException as error:
        _write(
            output / "incomplete.json",
            {
                "schema": 1,
                "status": "incomplete",
                "phase": phase,
                "error": f"{type(error).__name__}: {error}",
                "final_checkpoint_selection": f"checkpoint-{FINAL_STEP}",
            },
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=Path)
    mode.add_argument("--verify-reload", type=Path)
    parser.add_argument("--reload-output", type=Path)
    args = parser.parse_args()
    with cleanup_on_termination():
        if args.verify_reload:
            if args.reload_output is None:
                parser.error("--verify-reload requires --reload-output")
            result = verify_reload(json.loads(_read_regular(args.verify_reload, 65536)))
            _write(args.reload_output, result)
        else:
            if args.reload_output is not None:
                parser.error("--reload-output belongs only to the read-only verification mode")
            result = run(json.loads(_read_regular(args.config, 65536)))
    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
