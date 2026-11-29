"""One training run, end to end, for a thin notebook or script::

    rt = setup()                                                      # RunPod checks, HF cache
    cfg = RunConfig("rerank-4b-lora-v1", ModelConfig("reranker", "4B", "lora"), RerankTaskConfig(),
                    LoopConfig(epochs=1, grad_accum=2, select_metric="acc@1"))
    run = Run(cfg, rt)          # model, task, optimizer, scheduler, checkpoint hooks
    run.train()                 # resumes from the latest checkpoint; Ctrl-C saves one
    run.plot()                  # curves from history.jsonl
    run.export(push_to_hub="swu612/rbc-qwen3-reranker-4b-lora-v1")

The run folder is ``<root>/<out_dir>/<run_name>`` (checkpoints, best weights, history,
run_config.json, the exported ``model/``). ``run_config.json`` is the whole config,
flattened (``model.size``, ``loop.epochs``, ...); resuming refuses changed settings except
those in ``MAY_CHANGE``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import torch

from ..paths import PROJECT_ROOT
from .checkpoints import CheckpointHooks, LocalStorage
from .loop import (
    LoopConfig,
    TrainState,
    make_optimizer,
    make_scheduler,
    steps_per_epoch,
    train,
)
from .models import ModelConfig, build_model
from .tasks import EmbedTask, EmbedTaskConfig, RerankTask, RerankTaskConfig

# Settings a resumed run may change (everything else must match the checkpoint).
MAY_CHANGE = ("loop.epochs", "loop.eval_every", "loop.save_every", "loop.log_every", "loop.early_stop_patience",
              "task.val_limit", "task.eval_batch_size", "task.hf_data_repo", "save_optimizer", "push_to_hub",
              "root", "out_dir")
RERANK_METRICS = ("acc@1", "mrr", "top1_ancestor", "p_yes_gold")
EMBED_METRICS = ("acc@1", "recall@5", "recall@10", "mrr@10", "level1_acc@1", "level2_acc@1", "level3_acc@1",
                 "hier_f1@1")
DEFAULT_LR = {"lora": 1e-4, "full": 2e-5}


@dataclass(frozen=True)
class RunConfig:
    run_name: str
    model: ModelConfig
    task: RerankTaskConfig | EmbedTaskConfig
    loop: LoopConfig = field(default_factory=LoopConfig)
    lr: float | None = None              # None: 1e-4 for LoRA, 2e-5 for full fine-tuning (as the notebooks)
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    save_optimizer: bool = True          # False: weights-only checkpoints (full 8B: saves ~100 GB); resume restarts AdamW
    root: str | None = None              # project folder: data paths are relative to it (default: this checkout)
    out_dir: str = "artifacts/models"    # run folders go to <root>/<out_dir>/<run_name>
    push_to_hub: str | None = None       # default repo for export()

    def __post_init__(self):
        if not self.run_name or any(c in self.run_name for c in " /\\"):
            raise ValueError(f"run_name must be a folder name without spaces or slashes: {self.run_name!r}")
        want = RerankTaskConfig if self.model.kind == "reranker" else EmbedTaskConfig
        if not isinstance(self.task, want):
            raise TypeError(f"a {self.model.kind} model needs a {want.__name__}, got {type(self.task).__name__}")
        metrics = RERANK_METRICS if self.model.kind == "reranker" else EMBED_METRICS
        if self.loop.select_metric not in metrics:
            raise ValueError(f"select_metric {self.loop.select_metric!r} isn't a {self.model.kind} validation metric; "
                             f"use one of {metrics}")

    @property
    def learning_rate(self) -> float:
        return self.lr if self.lr is not None else DEFAULT_LR[self.model.method]

    @property
    def project_root(self) -> Path:
        return Path(self.root) if self.root else PROJECT_ROOT

    @property
    def run_dir(self) -> Path:
        return self.project_root / self.out_dir / self.run_name

    def to_dict(self) -> dict:
        """Flat, JSON-friendly view (``run_config.json``), e.g. {"model.size": "4B", "loop.epochs": 1}."""
        out = {}
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if dataclasses.is_dataclass(v):
                for k, x in dataclasses.asdict(v).items():
                    out[f"{f.name}.{k}"] = list(x) if isinstance(x, tuple) else x
            else:
                out[f.name] = v
        out["task.kind"] = self.model.kind
        out["learning_rate"] = self.learning_rate
        return out


class Run:
    """Everything one run needs, built in order: model -> task -> optimizer -> scheduler -> hooks."""

    def __init__(self, cfg: RunConfig, runtime=None, device: str | torch.device | None = None,
                 gpu_memory_gb: float | None = None, storage: LocalStorage | None = None, task=None,
                 verbose: bool = True):
        self.cfg = cfg
        self.device = torch.device(device or (runtime.device if runtime is not None else "cuda"))
        memory = gpu_memory_gb if gpu_memory_gb is not None else getattr(runtime, "gpu_memory_gb", None)
        self.storage = storage or getattr(runtime, "storage", None) or LocalStorage()
        self.model = build_model(cfg.model, self.device, memory)
        if task is None:
            cls = RerankTask if cfg.model.kind == "reranker" else EmbedTask
            task = cls(cfg.task, cfg.project_root)
        self.task = task
        self.optimizer = make_optimizer(self.model, cfg.learning_rate, cfg.weight_decay)
        self.total_steps = steps_per_epoch(len(task.batches(0)), cfg.loop.grad_accum) * cfg.loop.epochs
        self.scheduler = make_scheduler(self.optimizer, self.total_steps, cfg.warmup_ratio)
        self.hooks = CheckpointHooks(cfg.run_dir, self.model, self.optimizer, self.scheduler, cfg.to_dict(),
                                     self.storage, save_optimizer=cfg.save_optimizer)
        self.state: TrainState | None = None
        if verbose:
            print(self.summary())

    @property
    def run_dir(self) -> Path:
        return self.cfg.run_dir

    def summary(self) -> str:
        return (f"run {self.cfg.run_name} -> {self.run_dir}\n  model: {self.model.summary()}\n  data: {self.task.summary()}\n"
                f"  {self.total_steps:,} optimizer steps ({self.cfg.loop.epochs} epochs), lr {self.cfg.learning_rate:g}, "
                f"select {self.cfg.loop.select_metric}")

    def train(self, progress: bool = True, overwrite: bool = False) -> TrainState | None:
        """Resume from the latest checkpoint (or start fresh) and train to the end. An interrupt
        (stopping the cell) saves a checkpoint and returns None; run this again to continue.
        A run folder with files but no checkpoint is refused unless ``overwrite``."""
        if hasattr(self.task, "progress"):
            self.task.progress = progress
        state = self.hooks.resume(may_change=MAY_CHANGE, overwrite=overwrite)
        self.hooks.journal.write(self.summary())  # what this session trains, in train.log
        try:
            self.state = train(self.model, self.task, self.optimizer, self.scheduler, self.cfg.loop, state=state,
                               hooks=self.hooks, progress=progress)
        except KeyboardInterrupt:
            self.state = None  # the loop saved a checkpoint and reported the step
        return self.state

    def export(self, push_to_hub: str | None = None, verify: bool = True, index_db: str | Path | None = None) -> dict:
        """Best weights -> ``<run>/model`` (LoRA merged), checked against the project's inference
        code, optionally pushed; writes the config yaml and summary.json. See ``training.export``."""
        from .export import export_run

        return export_run(self, push_to_hub or self.cfg.push_to_hub, verify, index_db)

    def release(self) -> None:
        """Free the model, optimizer and task from GPU memory (e.g. before evaluating with a
        freshly loaded copy). The run folder is untouched; build a new ``Run`` to continue."""
        import gc

        self.model = self.optimizer = self.scheduler = None
        self.hooks.model = self.hooks.optimizer = self.hooks.scheduler = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def plot(self, **kw):
        from .report import plot_history

        return plot_history(self.run_dir, select_metric=self.cfg.loop.select_metric, **kw)
