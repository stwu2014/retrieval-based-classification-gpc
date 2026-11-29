"""Two-slot checkpoints, history, best weights and resume through files, on an ordinary
filesystem and a simulated Databricks Volume (no appends, no in-place overwrites)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from test_training_loop import (  # tests/ is on sys.path (rootdir import mode)
    ToyTask,
    TwoLayer,
)

from retrieval_based_classification.training import (
    CheckpointHooks,
    Checkpoints,
    LocalStorage,
    LoopConfig,
    TrainState,
    VolumeStorage,
    changed_settings,
    load_history,
    load_weights,
    make_optimizer,
    make_scheduler,
    save_weights,
    steps_per_epoch,
    train,
)

CFG = LoopConfig(epochs=3, grad_accum=2, eval_every=2, save_every=2, log_every=1)
RUN_CONFIG = {"lr": 0.05, "epochs": 3, "seed": 0}


def build(seed=0, peft=False):
    torch.manual_seed(seed)
    model = TwoLayer()
    if peft:
        import peft as p

        model = p.get_peft_model(model, p.LoraConfig(r=4, lora_alpha=8, target_modules=["emb", "proj"]))
    opt = make_optimizer(model, lr=0.05, weight_decay=0.0)
    sched = make_scheduler(opt, steps_per_epoch(10, CFG.grad_accum) * CFG.epochs, 0.1)
    return model, opt, sched


def quiet(hooks):
    hooks.report = lambda message: None
    return hooks


@pytest.fixture
def strict_volume(monkeypatch):
    """Make the filesystem behave like a Volume: no append / read-write opens, no overwriting
    an existing file in place, no rename onto an existing file."""
    real_open, real_replace = Path.open, os.replace

    def guarded_open(self, mode="r", *a, **kw):
        if "a" in mode or "+" in mode:
            raise OSError(29, "Illegal seek (append on a Volume)")
        if "w" in mode and self.exists():
            raise OSError(1, f"in-place overwrite of {self.name}")
        return real_open(self, mode, *a, **kw)

    def guarded_replace(src, dst):
        if Path(dst).exists():
            raise OSError(17, "rename onto an existing file")
        real_replace(src, dst)

    monkeypatch.setattr(Path, "open", guarded_open)
    monkeypatch.setattr(os, "replace", guarded_replace)


def test_slots_alternate_and_pointer_names_the_latest(tmp_path):
    model, opt, sched = build()
    ck = Checkpoints(tmp_path)
    assert ck.latest() is None
    for step, slot in [(2, "a"), (4, "b"), (6, "a")]:
        d = ck.save(model, opt, sched, TrainState(step=step), RUN_CONFIG)
        assert d.name == f"checkpoint-{slot}" and ck.latest() == d
        assert json.loads((tmp_path / "checkpoint.json").read_text()) == {"slot": slot, "step": step}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["checkpoint-a", "checkpoint-b", "checkpoint.json"]
    assert {p.name for p in (tmp_path / "checkpoint-a").iterdir()} == {
        "model.safetensors", "trainer_state.pt", "run_config.json"}


def test_crash_mid_save_keeps_the_previous_checkpoint(tmp_path, monkeypatch):
    model, opt, sched = build()
    ck = Checkpoints(tmp_path)
    ck.save(model, opt, sched, TrainState(step=2), RUN_CONFIG)

    def boom(*a, **kw):
        raise OSError("disk full")

    monkeypatch.setattr("retrieval_based_classification.training.checkpoints.torch_bytes", boom)
    with pytest.raises(OSError):
        ck.save(model, opt, sched, TrainState(step=4), RUN_CONFIG)  # slot b half-written
    assert ck.latest().name == "checkpoint-a"
    state, _ = ck.load(ck.latest(), model, opt, sched)
    assert state.step == 2


def test_broken_or_dangling_pointer_means_no_checkpoint(tmp_path):
    ck = Checkpoints(tmp_path)
    (tmp_path / "checkpoint.json").write_text("{not json")
    assert ck.latest() is None
    (tmp_path / "checkpoint.json").write_text(json.dumps({"slot": "b", "step": 4}))
    assert ck.latest() is None  # slot b doesn't exist


@pytest.mark.parametrize("volume", [False, True])
def test_interrupt_and_resume_through_files_matches_a_straight_run(tmp_path, request, volume):
    if volume:
        request.getfixturevalue("strict_volume")
    storage = VolumeStorage() if volume else LocalStorage()

    model, opt, sched = build()
    straight = train(model, ToyTask(), opt, sched, CFG,
                     hooks=quiet(CheckpointHooks(tmp_path / "straight", model, opt, sched, RUN_CONFIG, storage)),
                     progress=False)
    expected = {k: v.clone() for k, v in model.state_dict().items()}

    run = tmp_path / "run"
    model, opt, sched = build()
    hooks = quiet(CheckpointHooks(run, model, opt, sched, RUN_CONFIG, storage))
    assert hooks.resume() is None
    with pytest.raises(KeyboardInterrupt):
        train(model, ToyTask(interrupt_at=17), opt, sched, CFG, hooks=hooks, progress=False)

    model, opt, sched = build(seed=123)  # a new session: different init, restored from disk
    hooks = quiet(CheckpointHooks(run, model, opt, sched, RUN_CONFIG, storage))
    state = hooks.resume()
    assert state.step == 8 and state.epoch == 1
    resumed = train(model, ToyTask(), opt, sched, CFG, state=state, hooks=hooks, progress=False)

    assert resumed.step == straight.step == 15 and resumed.best_step == straight.best_step
    assert all(torch.equal(v, expected[k]) for k, v in model.state_dict().items())
    tr, va = load_history(run)
    steps = [r["step"] for r in tr]
    assert steps == list(range(1, 16))  # no duplicate lines from the resume
    assert [r["step"] for r in va] == [0, 2, 4, 6, 8, 10, 12, 14, 15]
    assert [r["loss"] for r in tr] == pytest.approx([r["loss"] for r in load_history(tmp_path / "straight")[0]])
    best = TwoLayer()
    load_weights(best, run / "model")  # best weights saved by save_best
    assert not list(run.rglob("*.tmp"))


def test_settings_guard_and_fresh_start(tmp_path):
    model, opt, sched = build()
    hooks = quiet(CheckpointHooks(tmp_path, model, opt, sched, RUN_CONFIG))
    hooks.history.log({"step": 99, "kind": "train", "loss": 1.0})  # leftovers from an old run
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "model.safetensors").write_bytes(b"exported")
    with pytest.raises(FileExistsError, match="no checkpoint"):  # would delete them: refused by default
        hooks.resume()
    assert (tmp_path / "model" / "model.safetensors").exists()
    assert hooks.resume(overwrite=True) is None and not (tmp_path / "history.jsonl").exists()
    assert not (tmp_path / "model").exists()
    hooks.save_checkpoint(TrainState(step=2))

    other = quiet(CheckpointHooks(tmp_path, *build(), {**RUN_CONFIG, "lr": 0.1, "epochs": 5}))
    with pytest.raises(RuntimeError, match=r"\['lr'\]"):
        other.resume(may_change=["epochs"])
    assert other.resume(may_change=["epochs", "lr"]).step == 2
    assert changed_settings({"a": 1, "b": 2}, {"a": 1, "c": 3}) == ["b", "c"]


def test_weights_only_checkpoint_resumes_without_optimizer(tmp_path):
    model, opt, sched = build()
    hooks = quiet(CheckpointHooks(tmp_path, model, opt, sched, RUN_CONFIG, save_optimizer=False))
    train(model, ToyTask(), opt, sched, LoopConfig(epochs=1, save_every=2, eval_every=100), hooks=hooks,
          progress=False)
    saved = torch.load(Checkpoints(tmp_path).latest() / "trainer_state.pt", weights_only=False)
    assert "optimizer" not in saved and "scheduler" in saved
    messages = []
    fresh = CheckpointHooks(tmp_path, *build(seed=5), RUN_CONFIG)
    fresh.report = messages.append
    assert fresh.resume().step == 10 and "AdamW moments restart" in messages[0]


def test_lora_adapter_round_trip_and_best_dir(tmp_path):
    pytest.importorskip("peft")
    model, opt, sched = build(peft=True)
    hooks = quiet(CheckpointHooks(tmp_path, model, opt, sched, RUN_CONFIG))
    assert hooks.best_dir.name == "best_adapter"
    train(model, ToyTask(), opt, sched, LoopConfig(epochs=1, eval_every=5, save_every=5), hooks=hooks,
          progress=False)
    assert (tmp_path / "best_adapter" / "adapter_model.safetensors").exists()
    assert (Checkpoints(tmp_path).latest() / "adapter_model.safetensors").exists()
    trained = {k: v.clone() for k, v in model.state_dict().items()}

    other, opt2, sched2 = build(seed=9, peft=True)
    other.get_base_model().load_state_dict(model.get_base_model().state_dict(), strict=False)  # same base
    state = quiet(CheckpointHooks(tmp_path, other, opt2, sched2, RUN_CONFIG)).resume()
    assert state.step == 10
    assert all(torch.equal(v, trained[k]) for k, v in other.state_dict().items() if "lora_" in k)


def test_full_model_with_tied_weights_round_trip(tmp_path):
    transformers = pytest.importorskip("transformers")
    cfg = transformers.Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                   num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                   tie_word_embeddings=True)
    torch.manual_seed(0)
    a = transformers.Qwen3ForCausalLM(cfg)
    save_weights(a, tmp_path / "m", LocalStorage())
    torch.manual_seed(1)
    b = transformers.Qwen3ForCausalLM(cfg)
    load_weights(b, tmp_path / "m")  # lm_head is tied: "missing" in the file, allowed
    assert all(torch.equal(v, a.state_dict()[k]) for k, v in b.state_dict().items())
    with pytest.raises(RuntimeError, match="doesn't match"):
        load_weights(TwoLayer(), tmp_path / "m")


@pytest.mark.parametrize("volume", [False, True])
def test_run_log_is_timestamped_and_survives_a_new_session(tmp_path, request, volume):
    from retrieval_based_classification.training.checkpoints import RunLog

    if volume:
        request.getfixturevalue("strict_volume")
    storage = VolumeStorage() if volume else LocalStorage()
    path = tmp_path / "train.log"
    RunLog(path, storage).write("first session")
    log = RunLog(path, storage)  # a new session: earlier lines are kept
    log.write("resuming at step 4\nsecond line")
    lines = path.read_text().splitlines()
    assert len(lines) == 3 and lines[0].endswith("  first session") and lines[1].endswith("  resuming at step 4")
    assert lines[2].strip() == "second line" and lines[2].startswith(" " * 21)  # continuation lines indented
    log.reset()
    assert not path.exists()
