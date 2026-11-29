"""Helpers shared by the training tasks: data files, autocast, inference batching."""

from __future__ import annotations

import shutil
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

import torch

from ...paths import PROJECT_ROOT


def resolve(path: str | Path, root: str | Path | None = None) -> Path:
    """``path`` as is if absolute, else under ``root`` (the project folder by default)."""
    p = Path(path)
    return p if p.is_absolute() else Path(root or PROJECT_ROOT) / p


def fetch(path: str | Path, root: str | Path | None = None, hf_repo: str | None = None,
          hf_path: str | None = None) -> Path:
    """A data file: the local copy, or (if missing and ``hf_repo`` is set) downloaded from that
    private Hugging Face dataset repo and copied to the local path, so the next run finds it."""
    local = resolve(path, root)
    if local.exists():
        return local
    if not hf_repo:
        raise FileNotFoundError(f"{local} not found: create it (see the README) or set hf_data_repo to download it")
    from huggingface_hub import hf_hub_download

    cached = hf_hub_download(hf_repo, hf_path or local.name, repo_type="dataset")
    local.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cached, local)
    return local


def autocast_for(device: torch.device) -> AbstractContextManager:
    """bf16 autocast on CUDA (the training precision); nothing elsewhere (CPU tests)."""
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
