from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModel

from .base import BaseEncoder, EncoderConfig

_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def resolve_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TorchEncoder(BaseEncoder):
    def __init__(self, config: EncoderConfig):
        super().__init__(config)
        self.device = resolve_device(config.device)
        self.model = (
            AutoModel.from_pretrained(config.model, dtype=_DTYPES[config.dtype])
            .to(self.device)
            .eval()
        )

    @property
    def dim(self) -> int:
        return self.model.config.hidden_size

    @torch.inference_mode()
    def _forward(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        tensors = {k: torch.from_numpy(v).to(self.device) for k, v in inputs.items()}
        hidden = self.model(**tensors).last_hidden_state
        return hidden.float().cpu().numpy()  # pooling happens in base.py
