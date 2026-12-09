"""Token-free immutable public LoRA retrieval and recipe/shape validation."""

import hashlib
import json
import math
import re
import shutil
import struct
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from competition.rlvr.policy_config import MODEL, REVISION

ADAPTER_REPO = "codecodes123/halo-cuda-first-action-qwen2.5-coder-7b"
FILES = {"adapter_config.json": 65536, "adapter_model.safetensors": 64 * 1024**2}


def select_model(model, revision):
    if model in ("base", MODEL):
        if revision not in (None, REVISION):
            raise ValueError("The base model revision is fixed by the experiment")
        return MODEL, REVISION
    if model != ADAPTER_REPO or not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Use the declared public adapter repository and its exact immutable 40-character commit")
    return model, revision


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_adapter(directory, base_config, recipe):
    """Accept the stock q/v LoRA topology, using safe tensor headers without loading any model code."""
    config = json.loads((directory / "adapter_config.json").read_text())
    expected = {
        "base_model_name_or_path": MODEL,
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": recipe["lora_r"],
        "lora_alpha": recipe["lora_alpha"],
        "lora_dropout": recipe["lora_dropout"],
        "bias": "none",
    }
    empty = (
        "auto_mapping",
        "modules_to_save",
        "rank_pattern",
        "alpha_pattern",
        "layers_pattern",
        "layers_to_transform",
        "layer_replication",
        "target_parameters",
        "trainable_token_indices",
        "exclude_modules",
        "alora_invocation_tokens",
        "loftq_config",
        "eva_config",
        "corda_config",
        "arrow_config",
        "astra_config",
        "kasa_config",
        "lora_ga_config",
        "monteclora_config",
        "velora_config",
        "megatron_config",
    )
    if (
        any(config.get(key) != value for key, value in expected.items())
        or type(config.get("r")) is not int
        or config.get("revision") not in (None, REVISION)
        or sorted(config.get("target_modules", [])) != sorted(recipe["lora_target_modules"])
        or config.get("init_lora_weights") is not True
        or any(config.get(key) for key in empty)
        or any(
            config.get(key, False)
            for key in (
                "use_dora",
                "use_rslora",
                "use_qalora",
                "use_bdlora",
                "lora_bias",
                "fan_in_fan_out",
                "ensure_weight_tying",
            )
        )
    ):
        raise ValueError("Public adapter configuration differs from the pinned stock Halo q/v LoRA recipe")
    if base_config.get("model_type") != "qwen2":
        raise ValueError("Expected the pinned Qwen2 base configuration")
    rank, hidden = recipe["lora_r"], base_config["hidden_size"]
    head = base_config.get("head_dim", hidden // base_config["num_attention_heads"])
    shapes = {}
    for layer in range(base_config["num_hidden_layers"]):
        for module, width in (
            ("q_proj", head * base_config["num_attention_heads"]),
            ("v_proj", head * base_config["num_key_value_heads"]),
        ):
            prefix = f"base_model.model.model.layers.{layer}.self_attn.{module}.lora_"
            shapes[prefix + "A.weight"] = [rank, hidden]
            shapes[prefix + "B.weight"] = [width, rank]
    path = directory / "adapter_model.safetensors"
    size = path.stat().st_size
    with path.open("rb") as stream:
        length = stream.read(8)
        if len(length) != 8:
            raise ValueError("Truncated safetensors header")
        length = struct.unpack("<Q", length)[0]
        if not 0 < length <= 1024**2 or length + 8 > size:
            raise ValueError("Unbounded or truncated safetensors header")
        header = json.loads(stream.read(length))
    header.pop("__metadata__", None)
    if set(header) != set(shapes):
        raise ValueError("Adapter must contain exactly every declared layer's q/v LoRA A/B tensors")
    spans = []
    for name, shape in shapes.items():
        item = header[name]
        offsets = item.get("data_offsets", [])
        if (
            set(item) != {"dtype", "shape", "data_offsets"}
            or item["shape"] != shape
            or item["dtype"] not in ("BF16", "F32")
            or len(offsets) != 2
            or any(type(value) is not int or value < 0 for value in offsets)
            or offsets[1] - offsets[0] != math.prod(shape) * (2 if item["dtype"] == "BF16" else 4)
        ):
            raise ValueError("Adapter tensor dtype, shape or byte span differs from the stock recipe")
        spans.append(offsets)
    spans.sort()
    if (
        spans[0][0] != 0
        or spans[-1][1] != size - length - 8
        or any(a[1] != b[0] for a, b in zip(spans, spans[1:], strict=False))
    ):
        raise ValueError("Adapter tensor spans overlap, omit data, or exceed the file")
    return {name: file_digest(directory / name) for name in FILES}


def download_adapter(revision, directory, cache_dir, base_config, recipe, *, api=None, download=None):
    """Download only two safe PEFT files from a public exact commit; never retry with credentials."""
    select_model(ADAPTER_REPO, revision)
    api = api or HfApi(token=False)
    download = download or hf_hub_download
    info = api.model_info(ADAPTER_REPO, revision=revision, files_metadata=True, token=False)
    if info.private is not False or info.sha != revision or info.gated:
        raise ValueError("The selected adapter must already be publicly readable without credentials at that commit")
    rows = {row.rfilename: row for row in info.siblings if row.rfilename in FILES}
    if set(rows) != set(FILES) or any(
        type(rows[name].size) is not int or not 0 < rows[name].size <= limit for name, limit in FILES.items()
    ):
        raise ValueError("Public adapter must provide the two bounded allowlisted PEFT files")
    directory.mkdir(mode=0o700)
    for name in FILES:
        source = Path(download(ADAPTER_REPO, name, revision=revision, cache_dir=str(cache_dir), token=False))
        if source.stat().st_size != rows[name].size:
            raise ValueError("Downloaded adapter size differs from its immutable Hub metadata")
        destination = directory / name
        with source.open("rb") as feed, destination.open("xb") as output:
            shutil.copyfileobj(feed, output)
        destination.chmod(0o600)
        lfs = rows[name].lfs
        if lfs and file_digest(destination) != lfs.sha256:
            raise ValueError("Downloaded adapter differs from its immutable LFS digest")
    return validate_adapter(directory, base_config, recipe)
