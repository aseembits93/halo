"""Pinned inference configuration, fingerprints, and credential-free worker environments."""

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path

MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
REVISION = "c03e6d358207e414f1eca0bb1891e29f1db0e242"
IDENTITY_TIMEOUT_SECONDS = 120
COMMAND_TIMEOUT_SECONDS = 180
CUDA_COMPILER_INCLUDE_PATH = "/usr/local/cuda/include:/usr/local/cuda/targets/x86_64-linux/include/cccl"


@dataclass(frozen=True)
class InferenceSettings:
    cache_dir: str
    adapter: str | None = None
    template_path: str = str(Path(__file__).with_name("qwen_action.jinja"))
    max_prompt_tokens: int = 8192
    max_new_tokens: int = 4096
    temperature: float = 0.8
    top_p: float = 1.0
    top_k: int = 0

    def __post_init__(self):
        if not isinstance(self.cache_dir, str) or not Path(self.cache_dir).is_absolute():
            raise ValueError("cache_dir must identify an absolute, predownloaded Hugging Face cache")
        for name in ("max_prompt_tokens", "max_new_tokens"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("temperature", "top_p"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.top_p > 1 or type(self.top_k) is not int or self.top_k < 0:
            raise ValueError("top_p must be at most one and top_k a nonnegative integer")
        if self.adapter is not None and not Path(self.adapter).is_absolute():
            raise ValueError("adapter must be an absolute checkpoint directory")


def settings_fingerprint(settings: InferenceSettings) -> str:
    return hashlib.sha256(json.dumps(asdict(settings), sort_keys=True, allow_nan=False).encode()).hexdigest()


def clean_environment(settings: InferenceSettings, home: Path) -> dict[str, str]:
    """Allow only runtime variables and use offline, credential-free model loading."""
    names = (
        "PATH",
        "LD_LIBRARY_PATH",
        "CUDA_HOME",
        "CUDA_PATH",
        "CUDA_VISIBLE_DEVICES",
        "NVIDIA_VISIBLE_DEVICES",
        "NVIDIA_DRIVER_CAPABILITIES",
        "TRITON_CUDACRT_PATH",
        "TRITON_CUDART_PATH",
        "TRITON_CUOBJDUMP_PATH",
        "TRITON_CUPTI_INCLUDE_PATH",
        "TRITON_CUPTI_LIB_PATH",
        "TRITON_NVDISASM_PATH",
        "TRITON_PTXAS_PATH",
        "LANG",
        "LC_ALL",
    )
    return {
        **{name: os.environ[name] for name in names if name in os.environ},
        "HOME": str(home),
        "HF_HOME": str(home / "hf"),
        "HF_HUB_CACHE": settings.cache_dir,
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        # Triton's host C helper includes cuda.h; GCC does not search CUDA_HOME by itself.
        # Fix the supported Hopper image paths instead of inheriting arbitrary compiler injection.
        "CPATH": CUDA_COMPILER_INCLUDE_PATH,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
