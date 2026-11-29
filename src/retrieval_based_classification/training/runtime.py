"""The training environment: a RunPod GPU pod with a network volume.

Fixed choices, checked up front so a run fails in seconds rather than hours in:

- **CUDA only, bf16 only.** Weights stay fp32; the forward pass runs under bf16 autocast.
  A GPU without bf16 (T4, V100) is refused rather than silently falling back to fp32.
- **The network volume** (``/workspace`` on RunPod) holds data, run folders and the
  Hugging Face cache, so all of it survives the pod being stopped or replaced.
- **HF_TOKEN** must be in the environment (a RunPod secret: set the pod's env var
  ``HF_TOKEN`` to ``{{ RUNPOD_SECRET_HF_TOKEN }}``). It's read where needed and never stored
  on ``Runtime``, in run configs or in checkpoints.

Call ``setup()`` first, before anything imports ``transformers`` / ``huggingface_hub``: they
read ``HF_HOME`` once, at import. (Setting ``HF_HOME`` in the pod's environment as well makes
the order irrelevant.)
"""

from __future__ import annotations

import os
import random
import sys
import warnings
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .checkpoints import LocalStorage

DEFAULT_VOLUME = "/workspace"
DTYPE = torch.bfloat16


@dataclass(frozen=True)
class Runtime:
    """What ``setup()`` checked and configured. Holds no secrets."""

    device: torch.device
    gpu: str
    gpu_memory_gb: float
    volume: Path
    hf_home: Path
    hf_user: str | None          # from the token check (None if not verified)
    storage: LocalStorage        # the volume is an ordinary filesystem

    def path(self, *parts: str) -> Path:
        """A path on the volume, e.g. ``rt.path("retrieval-based-classification", "data")``."""
        return self.volume.joinpath(*parts)

    def summary(self) -> str:
        return (f"GPU {self.gpu} ({self.gpu_memory_gb:.0f} GB), bf16 autocast | torch {torch.__version__} | "
                f"volume {self.volume} | HF cache {self.hf_home}"
                + (f" | Hugging Face user {self.hf_user}" if self.hf_user else ""))


def require_cuda_bf16() -> tuple[torch.device, str, float]:
    """The CUDA device, its name and memory; raises if there's no GPU or it lacks bf16."""
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA GPU found: run this on a RunPod GPU pod (check `nvidia-smi`)")
    name = torch.cuda.get_device_name(0)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"{name} doesn't support bf16 (pre-Ampere GPU such as T4/V100): pick an "
                           "A40, L40S, RTX 4090, A100 or H100 pod")
    memory = torch.cuda.get_device_properties(0).total_memory / 2**30
    return torch.device("cuda"), name, memory


def require_volume(volume: str | Path = DEFAULT_VOLUME) -> Path:
    """The mounted volume; raises if it's missing or not writable (pod started without it)."""
    v = Path(volume)
    if not v.is_dir():
        raise RuntimeError(f"volume {v} not found: attach the network volume to the pod (mounted at {DEFAULT_VOLUME})")
    if not os.access(v, os.W_OK):
        raise RuntimeError(f"volume {v} isn't writable")
    return v


def hf_token() -> str:
    """The Hugging Face token from the environment; raises if it isn't set."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN isn't set: add a RunPod secret HF_TOKEN and set the pod's environment "
                           "variable HF_TOKEN to {{ RUNPOD_SECRET_HF_TOKEN }}, then restart the pod")
    return token


def verify_hf_token() -> str:
    """Ask the Hub who the token belongs to (network call); raises if it's rejected."""
    from huggingface_hub import HfApi

    try:
        return HfApi(token=hf_token()).whoami()["name"]
    except Exception as e:
        raise RuntimeError(f"HF_TOKEN was rejected by the Hub ({type(e).__name__}); check the RunPod secret") from e


def use_volume_hf_cache(volume: Path) -> Path:
    """Point the Hugging Face cache at the volume (unless ``HF_HOME`` is already set), so model
    downloads survive the pod. Warns if huggingface_hub was imported first and so still uses
    another cache."""
    hf_home = Path(os.environ.setdefault("HF_HOME", str(volume / ".cache" / "huggingface")))
    if "huggingface_hub" in sys.modules:
        from huggingface_hub import constants

        if Path(constants.HF_HOME) != hf_home:
            warnings.warn(f"huggingface_hub was imported before setup(), so downloads go to {constants.HF_HOME}, "
                          f"not {hf_home}: call setup() first, or set HF_HOME in the pod's environment",
                          stacklevel=3)
    hf_home.mkdir(parents=True, exist_ok=True)
    return hf_home


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device


def autocast() -> AbstractContextManager:
    """bf16 autocast for the forward pass; weights (incl. LoRA) stay fp32."""
    return torch.autocast(device_type="cuda", dtype=DTYPE)


def setup(volume: str | Path = DEFAULT_VOLUME, seed: int = 0, verify_token: bool = True,
          tf32: bool = True, verbose: bool = True) -> Runtime:
    """Check the pod and configure the process for training. Call it first."""
    v = require_volume(volume)
    hf_home = use_volume_hf_cache(v)
    hf_token()  # fail fast, before any download
    user = verify_hf_token() if verify_token else None
    device, gpu, memory = require_cuda_bf16()
    if tf32:  # fp32 matmuls outside autocast (e.g. the optimizer's) use TF32 tensor cores
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    seed_everything(seed)
    rt = Runtime(device=device, gpu=gpu, gpu_memory_gb=memory, volume=v, hf_home=hf_home, hf_user=user,
                 storage=LocalStorage())
    if verbose:
        print(rt.summary())
    return rt
