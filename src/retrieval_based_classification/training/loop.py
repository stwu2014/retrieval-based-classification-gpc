"""The training loop shared by the embedder and reranker fine-tuning, independent of the task.

Same behaviour as the loop in the fine-tuning notebooks (``notebooks/build_*_notebook*.py``),
which it is extracted from:

- one optimizer step = ``grad_accum`` forward passes (fewer at the end of an epoch);
- optional validation before the first step (the baseline), then every ``eval_every`` steps
  and once at the end unless one just ran; the best score by ``select_metric`` is kept
  (``hooks.save_best``), and ``early_stop_patience`` evals without improvement stop the run;
- a checkpoint every ``save_every`` steps, at the end, and on KeyboardInterrupt;
- resumable: ``TrainState`` records the epoch and the batch inside it, so a resumed run
  continues with the same batches, provided ``task.batches(epoch)`` and ``task.loss`` are
  deterministic given (epoch, batch index), as in the notebooks.

What's task-specific stays outside: the data and the loss (``Task``), and where history,
checkpoints and the best model go (``Hooks``). The loop doesn't move tensors to a device or
autocast; the task's ``loss`` does that.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, fields
from typing import Any, Protocol

import torch


@dataclass(frozen=True)
class LoopConfig:
    epochs: int = 1
    grad_accum: int = 1               # forward passes per optimizer step
    grad_clip: float | None = 1.0     # max grad norm over the trainable parameters (None = no clipping)
    eval_every: int = 300             # optimizer steps
    save_every: int = 300             # optimizer steps
    log_every: int = 10               # optimizer steps
    select_metric: str = "acc@1"      # higher is better
    early_stop_patience: int | None = None   # stop after N evals without improvement (None = never)
    baseline_eval: bool = True        # validate before the first step

    def __post_init__(self):
        for name in ("epochs", "grad_accum", "eval_every", "save_every", "log_every"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.early_stop_patience is not None and self.early_stop_patience < 1:
            raise ValueError("early_stop_patience must be None or at least 1")


@dataclass
class TrainState:
    """Where a run is. Saved with every checkpoint (``to_dict``) and restored to resume."""

    step: int = 0                     # optimizer steps taken
    epoch: int = 0
    batch: int = 0                    # batches of ``epoch`` already used
    best: float | None = None         # best select_metric so far
    best_step: int | None = None
    bad_evals: int = 0                # evals since the last improvement
    baseline: dict | None = None      # metrics before training
    early_stopped: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> TrainState:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def finished(self, cfg: LoopConfig) -> bool:
        return self.early_stopped or self.epoch >= cfg.epochs


class Task(Protocol):
    """The task-specific half of training."""

    def batches(self, epoch: int) -> Sequence[Any]:
        """The epoch's batches in order (same epoch -> same batches, for resuming)."""

    def loss(self, model: torch.nn.Module, batch: Any, epoch: int, index: int) -> tuple[torch.Tensor, dict]:
        """Loss for one forward pass, plus numbers to average into the train log
        (e.g. ``{"listwise": 0.8}``). ``index`` is the batch's position in the epoch:
        seed any per-batch randomness from (epoch, index) so a resumed run repeats it."""

    def validate(self, model: torch.nn.Module) -> dict:
        """Validation metrics, including ``LoopConfig.select_metric``. Called in eval mode."""

    # Optional: ``log_fields() -> dict`` is merged into each train log line (and may reset counters).


class Hooks:
    """Where the loop's output goes; every method defaults to doing nothing (``report``
    prints). Subclass and override what the run needs."""

    def log(self, entry: dict) -> None:
        """One history line: ``kind`` "train" or "val", with step, epoch and the numbers."""

    def save_checkpoint(self, state: TrainState) -> None:
        """Save everything needed to resume: model/adapter, optimizer, scheduler, ``state``."""

    def save_best(self, state: TrainState) -> None:
        """Keep the current weights as the best so far (``state.best`` was just set)."""

    def report(self, message: str) -> None:
        from tqdm.auto import tqdm

        tqdm.write(message)


def steps_per_epoch(n_batches: int, grad_accum: int) -> int:
    return math.ceil(n_batches / grad_accum)


def warmup_cosine(total_steps: int, warmup_ratio: float) -> Callable[[int], float]:
    """LR multiplier: linear warmup over ``warmup_ratio`` of the steps, then cosine to 0
    (the notebooks' schedule; use with ``torch.optim.lr_scheduler.LambdaLR``)."""
    warm = max(1, int(total_steps * warmup_ratio))

    def factor(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        progress = (step - warm) / max(1, total_steps - warm)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return factor


def make_optimizer(model: torch.nn.Module, lr: float, weight_decay: float = 0.01) -> torch.optim.Optimizer:
    """AdamW over the trainable parameters only (LoRA adapters, or all unfrozen weights)."""
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)


def make_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float = 0.05):
    return torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(total_steps, warmup_ratio))


def fmt_metrics(metrics: dict) -> str:
    return "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items())


def _validate(model: torch.nn.Module, task: Task) -> dict:
    was_training = model.training
    model.eval()
    try:
        return task.validate(model)
    finally:
        model.train(was_training)


def train(
    model: torch.nn.Module,
    task: Task,
    optimizer: torch.optim.Optimizer,
    scheduler,
    cfg: LoopConfig,
    state: TrainState | None = None,
    hooks: Hooks | None = None,
    progress: bool = True,
) -> TrainState:
    """Train until ``cfg.epochs`` are done or early stopping, starting from ``state`` (a fresh
    run if None; a restored one to resume). Returns the final state. On KeyboardInterrupt a
    checkpoint is saved and the interrupt re-raised, so the run can be resumed later."""
    from tqdm.auto import tqdm

    state = state or TrainState()
    hooks = hooks or Hooks()
    if state.finished(cfg):
        hooks.report("this run already finished (raise epochs to continue it, or start a new run)")
        return state

    def evaluate_and_maybe_keep() -> bool:
        """Validate, log, keep the best. True if training should stop early."""
        metrics = _validate(model, task)
        hooks.log({"step": state.step, "epoch": state.epoch, "kind": "val", **metrics})
        if cfg.select_metric not in metrics:
            raise KeyError(f"validate() returned no {cfg.select_metric!r} (select_metric); got {list(metrics)}")
        score = metrics[cfg.select_metric]
        improved = state.best is None or score > state.best
        if improved:
            state.best, state.best_step, state.bad_evals = score, state.step, 0
            hooks.save_best(state)
        else:
            state.bad_evals += 1
        hooks.report(f"[val step {state.step}] {fmt_metrics(metrics)}" + ("  *best*" if improved else ""))
        return bool(cfg.early_stop_patience and state.bad_evals >= cfg.early_stop_patience)

    if cfg.baseline_eval and state.baseline is None and state.step == 0:
        state.baseline = _validate(model, task)  # no step taken yet: the starting model
        hooks.log({"step": 0, "epoch": 0, "kind": "val", **state.baseline})
        hooks.report(f"[baseline] {fmt_metrics(state.baseline)}")

    params = [p for p in model.parameters() if p.requires_grad]
    total = steps_per_epoch(len(task.batches(0)), cfg.grad_accum) * cfg.epochs
    model.train()
    stop = False
    running: list[dict] = []
    bar = tqdm(total=total, initial=state.step, desc="train", disable=not progress)
    try:
        while state.epoch < cfg.epochs and not stop:
            batches = task.batches(state.epoch)
            while state.batch < len(batches) and not stop:
                optimizer.zero_grad(set_to_none=True)
                n_acc = min(cfg.grad_accum, len(batches) - state.batch)
                for a in range(n_acc):  # one optimizer step = grad_accum forward passes
                    index = state.batch + a
                    loss, info = task.loss(model, batches[index], state.epoch, index)
                    (loss / n_acc).backward()
                    running.append({"loss": loss.item(), **info})
                if cfg.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

                state.step += 1
                state.batch += n_acc
                bar.update(1)

                if state.step % cfg.log_every == 0:
                    entry = {"step": state.step, "epoch": state.epoch, "kind": "train", **_mean(running)}
                    if scheduler is not None:
                        entry["lr"] = scheduler.get_last_lr()[0]
                    if hasattr(task, "log_fields"):  # optional: task-level counters (e.g. negative sources)
                        entry.update(task.log_fields())
                    hooks.log(entry)
                    bar.set_postfix(loss=f"{entry['loss']:.4f}")
                    running = []
                if state.step % cfg.eval_every == 0:
                    stop = evaluate_and_maybe_keep()
                if state.step % cfg.save_every == 0:
                    hooks.save_checkpoint(state)
            if not stop:
                state.epoch += 1
                state.batch = 0
        if stop:
            state.early_stopped = True
        elif state.step % cfg.eval_every != 0:  # final eval unless one just ran
            evaluate_and_maybe_keep()
        hooks.save_checkpoint(state)
        if state.best is not None:
            hooks.report(f"done: best {cfg.select_metric}={state.best:.4f} at step {state.best_step}")
    except KeyboardInterrupt:
        hooks.save_checkpoint(state)
        hooks.report(f"interrupted at step {state.step}; checkpoint saved, resume to continue")
        raise
    finally:
        bar.close()
    return state


def _mean(rows: list[dict]) -> dict:
    """Average every numeric field over the forward passes since the last log line."""
    keys = [k for k in rows[0] if isinstance(rows[0][k], int | float) and not isinstance(rows[0][k], bool)]
    return {k: sum(r[k] for r in rows) / len(rows) for k in keys}
