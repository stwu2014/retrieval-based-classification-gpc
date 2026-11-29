"""Trainable Qwen3 embedding and reranker models, at 0.6B, 4B or 8B, with LoRA or full
fine-tuning.

- ``TrainableEmbedder``: Qwen3-Embedding; ``embed(texts, prefix)`` = last-token pooling +
  L2 normalisation, the same vectors the project's ``TorchEncoder`` computes (``evaluation.retrieval`` / the LanceDB index), but with gradients.
- ``TrainableReranker``: Qwen3-Reranker; ``scores(queries, documents)`` = logit(yes) -
  logit(no) at the last position, tokenized by the project's ``reranker.PairEncoder``, so
  P(yes) = sigmoid(score) matches ``QwenReranker`` (``evaluation.reranking``) exactly.

Both keep the Hugging Face (or PEFT) model as ``.backbone``: ``training.checkpoints`` saves
and loads that (the LoRA adapter only, or the full weights), and export merges it.

Memory, the reason the sizes differ in what's practical (rough, before activations):

=========  =============================  ===========================================
size       full fine-tune (fp32 + AdamW)  LoRA (frozen base in base_dtype + adapters)
=========  =============================  ===========================================
0.6B       ~9 GB                          ~2.4 GB fp32 / ~1.2 GB bf16
4B         ~60 GB (80 GB GPU only)        ~8 GB bf16
8B         ~120 GB (doesn't fit one GPU)  ~15 GB bf16
=========  =============================  ===========================================

``check_fits`` refuses a run whose estimate exceeds the GPU and warns when it's close.
``base_dtype="auto"`` keeps fp32 weights where the earlier 0.6B runs did (so they're
reproducible) and stores the frozen base in bf16 for LoRA on 4B / 8B; trainable weights
(LoRA adapters, or everything in a full fine-tune) are always fp32.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch

from ..encoders import QWEN3_QUERY_PREFIX, EncoderConfig
from ..reranker import DEFAULT_INSTRUCTION, PairEncoder

Kind = Literal["embedding", "reranker"]
Size = Literal["0.6B", "4B", "8B"]
SIZES: tuple[str, ...] = ("0.6B", "4B", "8B")
KINDS: tuple[str, ...] = ("embedding", "reranker")

# Approximate parameter counts (billions); used for the memory estimate only.
PARAMS_B = {("embedding", "0.6B"): 0.6, ("embedding", "4B"): 4.0, ("embedding", "8B"): 7.6,
            ("reranker", "0.6B"): 0.6, ("reranker", "4B"): 4.0, ("reranker", "8B"): 8.2}
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
EMBEDDING_QUERY_PREFIX = QWEN3_QUERY_PREFIX
_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
GiB = 2**30


def hub_id(kind: Kind, size: Size) -> str:
    """The Qwen3 checkpoint for a kind and size, e.g. ``Qwen/Qwen3-Reranker-4B``."""
    if kind not in KINDS or size not in SIZES:
        raise ValueError(f"unknown model {kind} {size}; kinds {KINDS}, sizes {SIZES}")
    return f"Qwen/Qwen3-{'Embedding' if kind == 'embedding' else 'Reranker'}-{size}"


@dataclass(frozen=True)
class ModelConfig:
    """What to train. ``model`` overrides the checkpoint (e.g. a local copy or a fine-tuned
    model to continue from); ``size`` still sets the memory estimate."""

    kind: Kind
    size: Size = "0.6B"
    method: Literal["lora", "full"] = "lora"
    model: str | None = None
    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: tuple[str, ...] = LORA_TARGETS
    # Full fine-tuning
    freeze_embeddings: bool = False   # keep the token-embedding matrix frozen (~155M params at 0.6B)
    # Both
    base_dtype: Literal["auto", "fp32", "bf16"] = "auto"
    grad_checkpointing: bool = True
    attn_implementation: str = "sdpa"
    # Inputs (defaults = the project's configs/encoder.yaml and configs/reranker.yaml)
    max_length: int | None = None      # None: 128 tokens for embeddings, 512 for reranker pairs
    query_prefix: str = EMBEDDING_QUERY_PREFIX   # embedding only
    passage_prefix: str = ""                     # embedding only
    instruction: str = DEFAULT_INSTRUCTION       # reranker only
    extra: dict = field(default_factory=dict)    # passed to from_pretrained

    def __post_init__(self):
        hub_id(self.kind, self.size)  # validates kind and size
        if self.method not in ("lora", "full"):
            raise ValueError(f"method must be 'lora' or 'full', got {self.method!r}")
        if self.base_dtype not in ("auto", "fp32", "bf16"):
            raise ValueError(f"unknown base_dtype {self.base_dtype!r}")
        if self.method == "full" and self.base_dtype == "bf16":
            raise ValueError("full fine-tuning keeps fp32 weights (bf16 autocast handles the speed)")
        if self.method == "lora" and self.freeze_embeddings:
            raise ValueError("freeze_embeddings is for full fine-tuning (LoRA already freezes the base)")

    @property
    def checkpoint(self) -> str:
        return self.model or hub_id(self.kind, self.size)

    @property
    def length(self) -> int:
        return self.max_length or (128 if self.kind == "embedding" else 512)

    @property
    def weight_dtype(self) -> torch.dtype:
        """dtype of the (frozen, for LoRA) base weights."""
        if self.base_dtype != "auto":
            return _DTYPES[self.base_dtype]
        return torch.bfloat16 if self.method == "lora" and self.size != "0.6B" else torch.float32


def estimate_memory_gb(cfg: ModelConfig) -> float:
    """GPU memory for weights, gradients and optimizer state (GiB), before activations."""
    n = PARAMS_B[(cfg.kind, cfg.size)] * 1e9
    if cfg.method == "full":  # fp32 weights + fp32 grads + AdamW's two fp32 moments
        return n * 16 / GiB
    base = n * (2 if cfg.weight_dtype == torch.bfloat16 else 4)
    return (base + 0.01 * n * 16) / GiB  # adapters (~1% of params at r=16) with grads and AdamW


def check_fits(cfg: ModelConfig, gpu_memory_gb: float) -> float:
    """Raise if the estimate exceeds 90% of the GPU; warn above 70% (activations need room).
    Returns the estimate."""
    need = estimate_memory_gb(cfg)
    what = f"{cfg.method} {cfg.kind} {cfg.size}"
    if need > 0.9 * gpu_memory_gb:
        hint = " use method='lora'" if cfg.method == "full" else " use a bigger GPU or a smaller model"
        raise RuntimeError(f"{what} needs ~{need:.0f} GB before activations; the GPU has {gpu_memory_gb:.0f} GB:{hint}")
    if need > 0.7 * gpu_memory_gb:
        warnings.warn(f"{what} needs ~{need:.0f} GB of {gpu_memory_gb:.0f} GB before activations: keep batches "
                      "small (raise grad_accum instead)", stacklevel=2)
    return need


def _load_backbone(cfg: ModelConfig, device: torch.device):
    from transformers import AutoModel, AutoModelForCausalLM

    cls = AutoModel if cfg.kind == "embedding" else AutoModelForCausalLM
    model = cls.from_pretrained(cfg.checkpoint, dtype=cfg.weight_dtype, attn_implementation=cfg.attn_implementation,
                                **cfg.extra)
    model.config.use_cache = False  # no KV cache while training (and it conflicts with checkpointing)
    if cfg.method == "lora":
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
                                                 lora_dropout=cfg.lora_dropout,
                                                 target_modules=list(cfg.lora_targets)))
        # peft keeps adapters in fp32 even on a bf16 base (autocast_adapter_dtype=True).
    elif cfg.freeze_embeddings:
        model.get_input_embeddings().weight.requires_grad_(False)
    if cfg.grad_checkpointing:
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        if cfg.method == "lora":
            model.enable_input_require_grads()
    return model.to(device)


def trainable_summary(module: torch.nn.Module) -> str:
    total = sum(p.numel() for p in module.parameters())
    train = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return f"trainable {train / 1e6:,.1f}M of {total / 1e6:,.1f}M parameters ({100 * train / max(total, 1):.2f}%)"


class _Trainable(torch.nn.Module):
    def __init__(self, cfg: ModelConfig, backbone, tokenizer):
        super().__init__()
        self.cfg, self.backbone, self.tokenizer = cfg, backbone, tokenizer

    @property
    def device(self) -> torch.device:
        return next(self.backbone.parameters()).device

    def summary(self) -> str:
        return f"{self.cfg.method} {self.cfg.checkpoint} ({self.cfg.weight_dtype}) | {trainable_summary(self)}"


def last_token_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Hidden state of each sequence's last real token (left or right padding); the torch
    version of ``encoders.base.pool(..., "last")``."""
    t = mask.shape[1]
    last = t - 1 - torch.argmax(mask.flip(1).int(), dim=1)
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]


class TrainableEmbedder(_Trainable):
    def embed(self, texts: list[str], prefix: str = "") -> torch.Tensor:
        """Unit vectors (N, hidden) for ``prefix + text``; differentiable."""
        enc = self.tokenizer([prefix + t for t in texts], padding=True, truncation=True,
                             max_length=self.cfg.length, return_tensors="pt").to(self.device)
        hidden = self.backbone(**enc).last_hidden_state
        return torch.nn.functional.normalize(last_token_pool(hidden, enc["attention_mask"]).float(), dim=-1)

    def queries(self, titles: list[str]) -> torch.Tensor:
        return self.embed(titles, self.cfg.query_prefix)

    def passages(self, paths: list[str]) -> torch.Tensor:
        return self.embed(paths, self.cfg.passage_prefix)

    def as_encoder(self, model_ref: str, batch_size: int = 128, bf16: bool | None = None) -> EmbedderEncoder:
        """This model behind the project's encoder interface, e.g. for ``index.EmbeddingIndex``.
        ``model_ref`` names the current weights (a run + step, a Hub repo)."""
        return EmbedderEncoder(self, model_ref, batch_size, bf16)


class EmbedderEncoder:
    """A ``TrainableEmbedder`` behind the project's encoder interface (``encode(texts, kind)``
    -> unit float32 numpy rows, ``dim``, ``config``, ``name``), so ``index.tables`` can
    build and search with it. Runs without gradients, in eval mode, batched; bf16 autocast
    on CUDA (training precision) unless ``bf16=False``."""

    def __init__(self, model: TrainableEmbedder, model_ref: str, batch_size: int = 128,
                 bf16: bool | None = None):
        self.model, self.batch_size = model, batch_size
        self.bf16 = model.device.type == "cuda" if bf16 is None else bf16
        cfg = model.cfg
        # The fingerprint: model_ref names these weights; every input setting is included.
        self.config = EncoderConfig(model=model_ref, pooling="last", normalize=True, query_prefix=cfg.query_prefix,
                                    passage_prefix=cfg.passage_prefix, max_length=cfg.length,
                                    batch_size=batch_size, device=str(model.device),
                                    dtype="bf16" if self.bf16 else "fp32")
        self.dim = int(model.backbone.config.hidden_size)
        self.size = cfg.size  # for the index's table name

    @property
    def name(self) -> str:
        return self.config.name

    def encode(self, texts: Sequence[str], kind: str = "passage", show_progress: bool | None = None) -> np.ndarray:
        from tqdm.auto import tqdm

        if isinstance(texts, str):
            raise TypeError("encode() takes a list of strings, not a single string")
        prefix = self.config.query_prefix if kind == "query" else self.config.passage_prefix
        texts = list(texts)
        order = np.argsort([-len(t) for t in texts], kind="stable")  # similar lengths per batch
        out = np.empty((len(texts), self.dim), dtype=np.float32)
        starts = range(0, len(texts), self.batch_size)
        was_training = self.model.training
        self.model.eval()
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if self.bf16 else nullcontext()
        try:
            with torch.no_grad(), amp:
                for s in tqdm(starts, desc=f"encode[{kind}]",
                              disable=not (show_progress if show_progress is not None else len(starts) > 10)):
                    idx = order[s : s + self.batch_size]
                    out[idx] = self.model.embed([texts[i] for i in idx], prefix).float().cpu().numpy()
        finally:
            self.model.train(was_training)
        return out


class TrainableReranker(_Trainable):
    def __init__(self, cfg: ModelConfig, backbone, tokenizer):
        super().__init__(cfg, backbone, tokenizer)
        self.pairs = PairEncoder(tokenizer, cfg.instruction, cfg.length)

    def scores(self, queries: list[str], documents: list[str]) -> torch.Tensor:
        """logit(yes) - logit(no) per pair, shape (N,); P(yes) = sigmoid. Differentiable."""
        batch = {k: v.to(self.device) for k, v in self.pairs.batch(self.pairs.texts(queries, documents)).items()}
        logits = self.backbone(**batch, logits_to_keep=1).logits[:, -1, :]
        return self.pairs.yes_minus_no(logits)


def build_model(cfg: ModelConfig, device: torch.device | str = "cuda",
                gpu_memory_gb: float | None = None) -> TrainableEmbedder | TrainableReranker:
    """Load the checkpoint, apply LoRA or set up full fine-tuning, move it to ``device``.
    With ``gpu_memory_gb`` (``Runtime.gpu_memory_gb``) the memory estimate is checked first."""
    from transformers import AutoTokenizer

    if gpu_memory_gb is not None:
        check_fits(cfg, gpu_memory_gb)
    # Reranker: left padding, so the answer position is last (as QwenReranker). Embedding: the
    # tokenizer's default (right), as TorchEncoder and the embedder notebooks; pooling finds
    # the last real token either way, but padding side shifts position ids, so it must match.
    kw = {"padding_side": "left"} if cfg.kind == "reranker" else {}
    tokenizer = AutoTokenizer.from_pretrained(cfg.checkpoint, **kw)
    backbone = _load_backbone(cfg, torch.device(device))
    cls = TrainableEmbedder if cfg.kind == "embedding" else TrainableReranker
    return cls(cfg, backbone, tokenizer)
