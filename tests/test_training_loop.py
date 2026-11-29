"""The shared training loop: step counting, gradient accumulation, eval/save cadence, best
tracking, early stopping and exact resume. A tiny linear-regression task on CPU."""

from __future__ import annotations

import copy
import math
import random

import pytest
import torch

from retrieval_based_classification.training import (
    Hooks,
    LoopConfig,
    TrainState,
    make_optimizer,
    make_scheduler,
    steps_per_epoch,
    train,
    warmup_cosine,
)


class ToyTask:
    """y = x @ W_true; batches are shuffled index chunks, seeded by epoch. ``metric``
    overrides validation (a list consumed per call), ``interrupt_at`` raises
    KeyboardInterrupt on the n-th forward pass."""

    def __init__(self, n=40, batch=4, metric=None, interrupt_at=None):
        g = torch.Generator().manual_seed(0)
        self.x = torch.randn(n, 3, generator=g)
        self.y = self.x @ torch.tensor([[1.0], [-2.0], [0.5]])
        self.batch, self.metric, self.interrupt_at = batch, metric, interrupt_at
        self.calls = 0

    def batches(self, epoch):
        order = list(range(len(self.x)))
        random.Random(epoch).shuffle(order)
        return [order[i : i + self.batch] for i in range(0, len(order), self.batch)]

    def loss(self, model, batch, epoch, index):
        self.calls += 1
        if self.interrupt_at is not None and self.calls == self.interrupt_at:
            raise KeyboardInterrupt
        idx = torch.tensor(batch)
        loss = torch.nn.functional.mse_loss(model(self.x[idx]), self.y[idx])
        return loss, {"n": len(batch), "flag": True}

    def validate(self, model):
        if self.metric is not None:
            return {"acc@1": self.metric.pop(0)}
        with torch.no_grad():
            return {"acc@1": -torch.nn.functional.mse_loss(model(self.x), self.y).item()}


class Recorder(Hooks):
    def __init__(self, model=None, optimizer=None, scheduler=None):
        self.lines, self.saves, self.best_steps, self.messages = [], [], [], []
        self.model, self.optimizer, self.scheduler = model, optimizer, scheduler
        self.checkpoint = None

    def log(self, entry):
        self.lines.append(entry)

    def save_checkpoint(self, state):
        self.saves.append(state.step)
        if self.model is not None:  # in-memory checkpoint, like the notebooks' files
            self.checkpoint = copy.deepcopy({"model": self.model.state_dict(), "opt": self.optimizer.state_dict(),
                                             "sched": self.scheduler.state_dict(), "state": state.to_dict()})

    def save_best(self, state):
        self.best_steps.append(state.step)

    def report(self, message):
        self.messages.append(message)


def setup(cfg, lr=0.05):
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1, bias=False)
    opt = make_optimizer(model, lr=lr, weight_decay=0.0)
    sched = make_scheduler(opt, steps_per_epoch(10, cfg.grad_accum) * cfg.epochs, 0.1)
    return model, opt, sched


def test_steps_logging_eval_and_save_cadence():
    cfg = LoopConfig(epochs=2, grad_accum=3, eval_every=3, save_every=2, log_every=2)
    model, opt, sched = setup(cfg)
    task, rec = ToyTask(), Recorder()
    state = train(model, task, opt, sched, cfg, hooks=rec, progress=False)
    assert steps_per_epoch(10, 3) == 4 and state.step == 8 and state.epoch == 2 and state.batch == 0
    assert task.calls == 20  # every batch used once per epoch, the last step of each epoch has 1 pass
    vals = [line["step"] for line in rec.lines if line["kind"] == "val"]
    assert vals == [0, 3, 6, 8]  # baseline, every 3 steps, final eval (8 isn't a multiple of 3)
    assert rec.saves == [2, 4, 6, 8, 8]  # every 2 steps, plus the end-of-run save
    train_lines = [line for line in rec.lines if line["kind"] == "train"]
    assert [line["step"] for line in train_lines] == [2, 4, 6, 8]
    assert set(train_lines[0]) == {"step", "epoch", "kind", "loss", "n", "lr"}  # bools aren't averaged
    assert state.baseline is not None and state.best >= state.baseline["acc@1"]
    assert rec.lines[-1]["acc@1"] > state.baseline["acc@1"]  # it learns


def test_no_final_eval_when_one_just_ran_and_grad_accum_one():
    cfg = LoopConfig(epochs=1, eval_every=5, save_every=100, log_every=100, baseline_eval=False)
    model, opt, sched = setup(cfg)
    rec = Recorder()
    state = train(model, ToyTask(), opt, sched, cfg, hooks=rec, progress=False)
    assert state.step == 10
    assert [line["step"] for line in rec.lines if line["kind"] == "val"] == [5, 10]
    assert state.baseline is None and rec.saves == [10]


def test_best_tracking_and_early_stopping():
    cfg = LoopConfig(epochs=5, eval_every=2, save_every=100, early_stop_patience=2, baseline_eval=False)
    model, opt, sched = setup(cfg)
    rec = Recorder()
    task = ToyTask(metric=[0.1, 0.3, 0.2, 0.25, 0.9])
    state = train(model, task, opt, sched, cfg, hooks=rec, progress=False)
    assert rec.best_steps == [2, 4]  # improvements only
    assert state.best == 0.3 and state.best_step == 4 and state.bad_evals == 2
    assert state.early_stopped and state.step == 8 and state.finished(cfg)
    assert rec.saves == [8]
    again = Recorder()
    assert train(model, task, opt, sched, cfg, state=state, hooks=again, progress=False) is state
    assert again.lines == [] and "already finished" in again.messages[0]


def test_select_metric_must_be_returned():
    cfg = LoopConfig(epochs=1, select_metric="mrr")
    model, opt, sched = setup(cfg)
    with pytest.raises(KeyError, match="mrr"):
        train(model, ToyTask(), opt, sched, cfg, hooks=Recorder(), progress=False)


def test_interrupt_saves_and_resume_matches_an_uninterrupted_run():
    cfg = LoopConfig(epochs=3, grad_accum=2, eval_every=4, save_every=1000, log_every=1000)

    model, opt, sched = setup(cfg)
    straight = train(model, ToyTask(), opt, sched, cfg, hooks=Recorder(), progress=False)
    expected = model.weight.detach().clone()

    model, opt, sched = setup(cfg)
    rec = Recorder(model, opt, sched)
    with pytest.raises(KeyboardInterrupt):  # mid-step, in epoch 2
        train(model, ToyTask(interrupt_at=27), opt, sched, cfg, hooks=rec, progress=False)
    ck = rec.checkpoint
    assert ck["state"]["epoch"] == 2 and ck["state"]["step"] == 13 and ck["state"]["batch"] == 6

    model, opt, sched = setup(cfg)  # fresh process: rebuild, then restore
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    sched.load_state_dict(ck["sched"])
    resumed = train(model, ToyTask(), opt, sched, cfg, state=TrainState.from_dict(ck["state"]),
                    hooks=Recorder(), progress=False)
    assert resumed.step == straight.step == 15
    assert torch.equal(model.weight, expected)
    assert resumed.best == straight.best and resumed.best_step == straight.best_step


def test_more_epochs_continue_a_finished_run():
    cfg = LoopConfig(epochs=1, eval_every=100, save_every=100, baseline_eval=False)
    model, opt, sched = setup(LoopConfig(epochs=2))
    state = train(model, ToyTask(), opt, sched, cfg, hooks=Recorder(), progress=False)
    assert state.step == 10 and state.finished(cfg)
    state = train(model, ToyTask(), opt, sched, LoopConfig(epochs=2, eval_every=100, save_every=100,
                                                            baseline_eval=False),
                  state=state, hooks=Recorder(), progress=False)
    assert state.step == 20 and state.epoch == 2


def test_warmup_cosine_and_state_roundtrip():
    f = warmup_cosine(100, 0.1)
    assert f(0) == pytest.approx(0.1) and f(9) == pytest.approx(1.0) and f(10) == pytest.approx(1.0)
    assert f(55) == pytest.approx(0.5) and f(100) == pytest.approx(0.0, abs=1e-12)
    assert math.isclose(warmup_cosine(10, 0.0)(0), 1.0)  # at least one warmup step
    s = TrainState(step=3, best=0.4, baseline={"acc@1": 0.1})
    assert TrainState.from_dict({**s.to_dict(), "unknown": 1}) == s
    with pytest.raises(ValueError):
        LoopConfig(grad_accum=0)


class TwoLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Linear(3, 8)   # stands in for the token embeddings
        self.proj = torch.nn.Linear(8, 1)

    def forward(self, x):
        return self.proj(torch.relu(self.emb(x)))


def _run(model):
    cfg = LoopConfig(epochs=2, grad_accum=2, eval_every=100, save_every=100)
    opt = make_optimizer(model, lr=0.05, weight_decay=0.0)
    sched = make_scheduler(opt, steps_per_epoch(10, 2) * 2, 0.1)
    return train(model, ToyTask(), opt, sched, cfg, hooks=Recorder(), progress=False)


def test_lora_trains_only_the_adapters():
    peft = pytest.importorskip("peft")
    torch.manual_seed(0)
    base = TwoLayer()
    frozen = {k: v.clone() for k, v in base.state_dict().items()}
    model = peft.get_peft_model(base, peft.LoraConfig(r=4, lora_alpha=8, target_modules=["emb", "proj"]))
    lora = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    assert lora and all("lora_" in n for n in lora)
    state = _run(model)
    assert state.best > state.baseline["acc@1"]  # it learns
    after = dict(model.named_parameters())
    assert any(not torch.equal(after[n], v) for n, v in lora.items())  # adapters moved
    for k, v in model.get_base_model().state_dict().items():  # base weights untouched
        if "lora_" not in k:
            assert torch.equal(v, frozen[k.replace("base_layer.", "")])


def test_full_trains_everything_except_frozen_weights():
    torch.manual_seed(0)
    model = TwoLayer()
    model.emb.weight.requires_grad_(False)  # like freeze_embeddings=True
    emb_before, proj_before = model.emb.weight.clone(), model.proj.weight.clone()
    state = _run(model)
    assert state.best > state.baseline["acc@1"]
    assert torch.equal(model.emb.weight, emb_before) and not torch.equal(model.proj.weight, proj_before)
