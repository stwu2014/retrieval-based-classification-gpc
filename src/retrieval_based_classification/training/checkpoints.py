"""Resumable checkpoints for ``training.loop``: two alternating slots, a pointer, history and
the best model. Extracted from the fine-tuning notebooks.

Run folder layout::

    <run_dir>/
      checkpoint-a/  checkpoint-b/   written alternately; each holds the weights (LoRA adapter
                                     or full model), trainer_state.pt (TrainState, scheduler,
                                     optimizer unless save_optimizer=False) and run_config.json
      checkpoint.json                names the latest *complete* slot; replaced only after the
                                     slot is fully written, so a crash mid-save loses at most one
                                     save interval, never the run
      history.jsonl                  one line per train log / validation
      train.log                      timestamped messages: resumes, validations, best, done, export steps
      <best_dir>/                    best weights by the select metric ("best_adapter" for LoRA,
                                     "model" for full fine-tuning)

Two slots instead of one folder per save keep disk use flat (a full fine-tuning checkpoint
with optimizer state is ~7 GB) and avoid filling Google Drive's trash.

Where the files go is a ``Storage``: ``LocalStorage`` for ordinary filesystems (local disk,
Google Drive, a RunPod volume) or ``VolumeStorage`` for Databricks Unity Catalog Volumes,
which only accept whole files written front to back (no appends, seeks, or in-place
overwrites).
"""

from __future__ import annotations

import io
import json
import logging
import os
import shutil
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

import torch

from .loop import Hooks, TrainState

SLOTS = ("a", "b")
POINTER = "checkpoint.json"
HISTORY = "history.jsonl"
RUN_LOG = "train.log"
logger = logging.getLogger("retrieval_based_classification.training")
TRAINER_STATE = "trainer_state.pt"
RUN_CONFIG = "run_config.json"   # not config.json: that's the model's own file in a full checkpoint


# --- Storage ------------------------------------------------------------------------------


class LocalStorage:
    """An ordinary filesystem: files are overwritten in place, history is appended to."""

    append_ok = True

    def write(self, path: Path, data: bytes | str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            path.write_bytes(data)
        else:
            path.write_text(data, encoding="utf-8")

    def append_line(self, path: Path, line: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def clear_dir(self, d: Path) -> None:
        """Before ``save_pretrained`` into ``d``: nothing to do (it overwrites in place)."""
        d.mkdir(parents=True, exist_ok=True)

    def replace(self, tmp: Path, dst: Path) -> None:
        os.replace(tmp, dst)

    def remove_tree(self, d: Path) -> None:
        shutil.rmtree(d, ignore_errors=True)


class VolumeStorage(LocalStorage):
    """Databricks Unity Catalog Volumes: every file is deleted and written whole, history is
    rewritten instead of appended to, and a rename onto an existing file deletes it first."""

    append_ok = False

    def write(self, path: Path, data: bytes | str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        with path.open("wb") as f:
            f.write(data if isinstance(data, bytes) else data.encode("utf-8"))

    def append_line(self, path: Path, line: str) -> None:
        raise OSError("Volumes don't support appends; History rewrites the file instead")

    def clear_dir(self, d: Path) -> None:
        """Before ``save_pretrained`` into ``d``: delete the files it would overwrite."""
        d.mkdir(parents=True, exist_ok=True)
        for f in d.rglob("*"):
            if f.is_file():
                f.unlink()

    def replace(self, tmp: Path, dst: Path) -> None:
        try:
            os.replace(tmp, dst)
        except OSError:
            dst.unlink(missing_ok=True)
            os.replace(tmp, dst)


def torch_bytes(obj) -> bytes:
    """``torch.save`` into memory (its zip writer may seek), so the file is written in one go."""
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


# --- History ------------------------------------------------------------------------------


class History:
    """``history.jsonl``: appended to on an ordinary filesystem; kept in memory and rewritten
    whole on a Volume."""

    def __init__(self, path: Path, storage: LocalStorage):
        self.path, self.storage = path, storage
        self.lines: list[str] = []

    def log(self, entry: dict) -> None:
        line = json.dumps(entry)
        self.lines.append(line)
        if self.storage.append_ok:
            self.storage.append_line(self.path, line)
        else:
            self.storage.write(self.path, "\n".join(self.lines) + "\n")

    def reset(self) -> None:
        self.lines = []
        self.path.unlink(missing_ok=True)

    def resume(self, step: int) -> None:
        """Continue a resumed run: keep the lines up to the checkpoint's ``step`` and drop the
        ones logged after it (they would be logged again)."""
        kept = [line for line in _read_lines(self.path) if json.loads(line).get("step", 0) <= step]
        self.lines = kept
        if self.path.exists():
            self.storage.write(self.path, "".join(line + "\n" for line in kept))


class RunLog:
    """``train.log``: timestamped messages. Appended on an ordinary filesystem; kept in memory
    and rewritten whole on a Volume (loaded first, so a resumed session keeps the old lines)."""

    def __init__(self, path: Path, storage: LocalStorage):
        self.path, self.storage = path, storage
        self.lines: list[str] = [] if storage.append_ok else _read_lines(path)

    def write(self, message: str) -> None:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        new = [f"{stamp}  {line}" if i == 0 else f"{' ' * 21}{line}" for i, line in enumerate(message.splitlines() or [""])]
        if self.storage.append_ok:
            for line in new:
                self.storage.append_line(self.path, line)
        else:
            self.lines += new
            self.storage.write(self.path, "\n".join(self.lines) + "\n")

    def reset(self) -> None:
        self.lines = []
        self.path.unlink(missing_ok=True)


def _read_lines(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_history(run_dir: str | Path) -> tuple[list[dict], list[dict]]:
    """(train lines, validation lines) of a run, e.g. for plotting."""
    rows = [json.loads(line) for line in _read_lines(Path(run_dir) / HISTORY)]
    return [r for r in rows if r.get("kind") == "train"], [r for r in rows if r.get("kind") == "val"]


# --- Model weights --------------------------------------------------------------------------


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    """The Hugging Face / PEFT model inside a ``training.models`` wrapper (``.backbone``)."""
    return getattr(model, "backbone", model)


def is_peft(model: torch.nn.Module) -> bool:
    return hasattr(unwrap(model), "peft_config")


def save_weights(model: torch.nn.Module, d: Path, storage: LocalStorage) -> None:
    """The trainable part of ``model`` into ``d``: the LoRA adapter for a PEFT model, else
    the full model (``save_pretrained``, or ``model.safetensors`` for a plain module)."""
    model = unwrap(model)
    storage.clear_dir(d)
    if hasattr(model, "save_pretrained"):
        model.save_pretrained(d)
    else:
        from safetensors.torch import save

        storage.write(d / "model.safetensors", save({k: v.contiguous() for k, v in model.state_dict().items()}))


def load_weights(model: torch.nn.Module, d: Path) -> None:
    """Load what ``save_weights`` wrote back into ``model`` (same architecture)."""
    from safetensors.torch import load_file

    model = unwrap(model)
    if is_peft(model):
        from peft import set_peft_model_state_dict

        set_peft_model_state_dict(model, load_file(d / "adapter_model.safetensors"))
        return
    files = sorted(d.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors weights in {d}")
    sd = {}
    for f in files:
        sd.update(load_file(f))
    result = model.load_state_dict(sd, strict=False)
    tied = set(getattr(model, "_tied_weights_keys", None) or ())  # e.g. lm_head tied to the embeddings
    missing = [k for k in result.missing_keys if k not in tied]
    if missing or result.unexpected_keys:
        raise RuntimeError(f"checkpoint doesn't match the model: missing {missing[:5]}, "
                           f"unexpected {result.unexpected_keys[:5]}")


# --- Checkpoints --------------------------------------------------------------------------


class Checkpoints:
    """The two checkpoint slots and their pointer in ``run_dir``."""

    def __init__(self, run_dir: str | Path, storage: LocalStorage | None = None):
        self.run_dir = Path(run_dir)
        self.storage = storage or LocalStorage()
        self.slots = {s: self.run_dir / f"checkpoint-{s}" for s in SLOTS}
        self.pointer = self.run_dir / POINTER

    def latest(self) -> Path | None:
        """The slot named by the pointer, or None (fresh run, or nothing complete yet)."""
        if not self.pointer.exists():
            return None
        try:
            slot = json.loads(self.pointer.read_text())["slot"]
        except (ValueError, KeyError):
            return None
        d = self.slots.get(slot)
        return d if d is not None and (d / TRAINER_STATE).exists() else None

    def save(self, model, optimizer, scheduler, state: TrainState, run_config: dict,
             save_optimizer: bool = True) -> Path:
        """Write the slot the pointer doesn't name, then point at it."""
        current = self.latest()
        slot = "b" if current is not None and current.name == "checkpoint-a" else "a"
        d = self.slots[slot]
        save_weights(model, d, self.storage)
        trainer = {**state.to_dict(), "scheduler": scheduler.state_dict() if scheduler is not None else None}
        if save_optimizer:
            trainer["optimizer"] = optimizer.state_dict()
        self.storage.write(d / TRAINER_STATE, torch_bytes(trainer))
        self.storage.write(d / RUN_CONFIG, json.dumps(run_config, indent=1, default=str))
        tmp = self.run_dir / (POINTER + ".tmp")
        self.storage.write(tmp, json.dumps({"slot": slot, "step": state.step}))
        self.storage.replace(tmp, self.pointer)
        return d

    def load(self, d: Path, model, optimizer, scheduler) -> tuple[TrainState, bool]:
        """Restore weights, optimizer (if saved) and scheduler from slot ``d``. Returns the
        state and whether optimizer state was restored."""
        load_weights(model, d)
        saved = torch.load(d / TRAINER_STATE, map_location="cpu", weights_only=False)
        had_optimizer = "optimizer" in saved
        if had_optimizer:
            optimizer.load_state_dict(saved.pop("optimizer"))
        sched = saved.pop("scheduler", None)
        if scheduler is not None and sched is not None:
            scheduler.load_state_dict(sched)
        return TrainState.from_dict(saved), had_optimizer

    def run_config(self, d: Path) -> dict:
        return json.loads((d / RUN_CONFIG).read_text())


def changed_settings(saved: dict, current: dict, may_change: Iterable[str] = ()) -> list[str]:
    """Settings that differ between a checkpoint's run config and the current one, ignoring
    ``may_change`` (e.g. epochs, eval_every, push_to_hub)."""
    skip = set(may_change)
    return [k for k in sorted(set(saved) | set(current)) if k not in skip and saved.get(k) != current.get(k)]


# --- Hooks + resume -----------------------------------------------------------------------


class CheckpointHooks(Hooks):
    """``training.loop`` hooks that write history, checkpoints and the best model into a run
    folder. ``best_dir`` defaults to ``best_adapter`` for a PEFT model, else ``model``."""

    def __init__(self, run_dir: str | Path, model, optimizer, scheduler, run_config: dict,
                 storage: LocalStorage | None = None, best_dir: str | Path | None = None,
                 save_optimizer: bool = True):
        self.storage = storage or LocalStorage()
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints = Checkpoints(self.run_dir, self.storage)
        self.history = History(self.run_dir / HISTORY, self.storage)
        self.journal = RunLog(self.run_dir / RUN_LOG, self.storage)
        self.model, self.optimizer, self.scheduler = model, optimizer, scheduler
        self.run_config, self.save_optimizer = run_config, save_optimizer
        self.best_dir = self.run_dir / (best_dir or ("best_adapter" if is_peft(model) else "model"))

    def log(self, entry: dict) -> None:
        self.history.log(entry)

    def report(self, message: str) -> None:
        """Print (above any progress bar), append to train.log, and send to the
        ``retrieval_based_classification.training`` logger (for CLI / tmux runs that configure logging)."""
        super().report(message)
        self.journal.write(message)
        logger.info(message)

    def save_checkpoint(self, state: TrainState) -> None:
        self.checkpoints.save(self.model, self.optimizer, self.scheduler, state, self.run_config,
                              self.save_optimizer)

    def save_best(self, state: TrainState) -> None:
        save_weights(self.model, self.best_dir, self.storage)

    def resume(self, may_change: Iterable[str] = (), overwrite: bool = False) -> TrainState | None:
        """Restore the latest checkpoint into the model, optimizer and scheduler and return its
        state, or start fresh and return None. Raises if the checkpoint was made with different
        settings (other than ``may_change``), and, unless ``overwrite``, if the folder has files
        but no checkpoint (an exported model, another run's history): starting fresh would delete them."""
        d = self.checkpoints.latest()
        if d is None:
            leftovers = sorted(str(f.relative_to(self.run_dir)) for f in self.run_dir.rglob("*") if f.is_file())
            if leftovers and not overwrite:
                raise FileExistsError(f"{self.run_dir} has files but no checkpoint ({', '.join(leftovers[:4])}"
                                      f"{', ...' if len(leftovers) > 4 else ''}): starting fresh would delete its history and "
                                      "best weights. Use a new run_name, or overwrite=True")
            self.history.reset()
            self.journal.reset()
            self.storage.remove_tree(self.best_dir)
            self.report(f"starting a new run in {self.run_dir}")
            return None
        changed = changed_settings(self.checkpoints.run_config(d), self.run_config, may_change)
        if changed:
            raise RuntimeError(f"checkpoint {d} was made with different settings {changed}; use a new run folder")
        state, had_optimizer = self.checkpoints.load(d, self.model, self.optimizer, self.scheduler)
        self.history.resume(state.step)
        self.report(f"resuming at step {state.step} (epoch {state.epoch}, batch {state.batch}), best {state.best}"
                    + ("" if had_optimizer else "; no optimizer state saved: AdamW moments restart from zero"))
        return state
