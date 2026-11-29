"""Finish a run: best weights -> a standalone model folder the rest of the project can load.

``export_run(run)`` (``Run.export``):

1. loads the best weights by the select metric (``best_adapter/`` or ``model/``; the latest
   checkpoint if no validation ran);
2. LoRA: merges the adapter into the base weights and checks the merged model gives the
   same outputs as the adapter model;
3. writes ``<run>/model/`` (weights + tokenizer; for full fine-tuning the best weights are
   already there);
4. ``verify``: loads ``model/`` with the project's *inference* code (``QwenReranker`` /
   ``TorchEncoder``, what ``evaluation.reranking`` / ``retrieval`` use) and checks it matches
   the trained model on a few validation inputs;
5. optional ``push_to_hub`` (private; with summary.json, history.jsonl, run_config.json);
6. writes ``reranker_<run>.yaml`` / ``encoder_<run>.yaml`` for the CLI and ``summary.json``;
7. embedder + ``index_db``: builds its LanceDB taxonomy table (``qwen3-embedding-<size>-<dim>D-<run>``),
   fingerprinted with the same model reference as the yaml, so the CLI can search it.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml

from .checkpoints import TRAINER_STATE, load_weights, save_weights
from .models import TrainableEmbedder, TrainableReranker
from .tasks.common import autocast_for

GiB = 2**30


def _best_source(run) -> Path:
    best = run.hooks.best_dir
    if (best / "adapter_model.safetensors").exists() or any(best.glob("*.safetensors")):
        return best
    latest = run.hooks.checkpoints.latest()
    if latest is None:
        raise FileNotFoundError(f"nothing to export in {run.run_dir}: train first")
    return latest


@torch.no_grad()
def _outputs(model, task, inputs) -> np.ndarray:
    """P(yes) per pair (reranker) or query vectors (embedder), in eval mode."""
    was = model.training
    model.eval()
    try:
        with autocast_for(model.device):
            if isinstance(model, TrainableReranker):
                return torch.sigmoid(model.scores(*inputs).float()).cpu().numpy()
            return model.queries(inputs).float().cpu().numpy()
    finally:
        model.train(was)


def _compare(kind: str, a: np.ndarray, b: np.ndarray) -> float:
    """Max P(yes) difference (reranker) or 1 - min cosine (embedder)."""
    if kind == "reranker":
        return float(np.abs(a - b).max())
    return float(1 - (a * b).sum(1).min())


def _tolerance(device: torch.device, base_bf16: bool) -> float:
    # bf16 autocast in training vs fp32/bf16 weights at inference: small, expected differences.
    return 0.03 if device.type == "cuda" or base_bf16 else 1e-3


def _train_state(run) -> dict:
    if run.state is not None:
        return run.state.to_dict()
    latest = run.hooks.checkpoints.latest()
    if latest is None:
        return {}
    saved = torch.load(latest / TRAINER_STATE, map_location="cpu", weights_only=False)
    return {k: v for k, v in saved.items() if k not in ("optimizer", "scheduler")}


def export_run(run, push_to_hub: str | None = None, verify: bool = True, index_db: str | Path | None = None) -> dict:
    cfg, model, task, storage = run.cfg, run.model, run.task, run.storage
    say = run.hooks.report  # printed, in train.log, and to the training logger
    mcfg = cfg.model
    run_dir = run.run_dir
    final_dir = run_dir / "model"

    run.optimizer.state.clear()  # AdamW moments are ~2x the trainable weights: free them first
    if run.device.type == "cuda":
        torch.cuda.empty_cache()

    src = _best_source(run)
    state = _train_state(run)
    say(f"export: loading {'the best' if src == run.hooks.best_dir else 'the latest checkpoint'} weights from {src} "
        f"(best {cfg.loop.select_metric}={state.get('best')} at step {state.get('best_step')})")
    load_weights(model, src)
    inputs = task.check_pairs() if mcfg.kind == "reranker" else task.check_texts()
    ref = _outputs(model, task, inputs)
    tol = _tolerance(run.device, mcfg.weight_dtype == torch.bfloat16)
    report = {"source": str(src)}

    if mcfg.method == "lora":
        merged = model.backbone.merge_and_unload()
        cls = TrainableReranker if mcfg.kind == "reranker" else TrainableEmbedder
        final = cls(mcfg, merged, model.tokenizer)
        report["merge_diff"] = _compare(mcfg.kind, ref, _outputs(final, task, inputs))
        say(f"export: merged the LoRA adapter (difference vs adapter {report['merge_diff']:.5f}, tolerance {tol})")
        if report["merge_diff"] > tol:
            raise RuntimeError(f"merged model differs from the adapter model ({report['merge_diff']:.4f} > {tol})")
        save_weights(final, final_dir, storage)
        run.model = final
    else:
        final = model
        if src != final_dir:  # no validation ran: export the latest checkpoint's weights
            save_weights(final, final_dir, storage)
    with tempfile.TemporaryDirectory() as tmp:  # tokenizer files, each written whole (works on Volumes too)
        final.tokenizer.save_pretrained(tmp)
        for f in Path(tmp).iterdir():
            if f.is_file():
                storage.write(final_dir / f.name, f.read_bytes())
    report["size_gb"] = sum(f.stat().st_size for f in final_dir.rglob("*") if f.is_file()) / 1e9
    say(f"export: saved {final_dir} ({report['size_gb']:.2f} GB)")

    dtype = "bf16" if mcfg.weight_dtype == torch.bfloat16 else "fp32"
    if verify:
        say(f"export: checking {final_dir.name}/ with the project's inference code "
            f"({'QwenReranker' if mcfg.kind == 'reranker' else 'TorchEncoder'}, {dtype})")
        report["inference_diff"] = _verify(final_dir, mcfg, inputs, ref, run.device, dtype)
        say(f"export: inference check difference {report['inference_diff']:.5f} (tolerance {tol})")
        if report["inference_diff"] > tol:
            raise RuntimeError(f"{final_dir} loaded with the project's inference code differs from the trained model "
                               f"({report['inference_diff']:.4f} > {tol})")

    model_ref = str(final_dir)
    if push_to_hub:
        say(f"export: pushing to https://huggingface.co/{push_to_hub} (private)")
        model_ref = _push(final, run_dir, push_to_hub)

    summary = {"run_name": cfg.run_name, "config": cfg.to_dict(), "best_step": state.get("best_step"),
               "best": state.get("best"), "baseline": state.get("baseline"), "model": model_ref, "export": report}
    storage.write(run_dir / "summary.json", json.dumps(summary, indent=1, default=str))
    if push_to_hub:
        _upload_training_files(run_dir, push_to_hub)
        say(f"export: pushed the model and training/summary.json, history.jsonl, run_config.json to {push_to_hub}")

    if mcfg.kind == "reranker":
        config_path = run_dir / f"reranker_{cfg.run_name}.yaml"
        raw = {"reranker": {"model": model_ref, "instruction": mcfg.instruction, "max_length": mcfg.length,
                            "batch_size": 16, "device": "auto", "dtype": dtype}}
        hint = f'evaluation.reranking("configs/encoder_full_en_masking_v1.yaml", "{config_path}", translated={{T}})'
    else:
        from ..index import table_name

        dim = int(final.backbone.config.hidden_size)
        raw = {"table": table_name(mcfg.size, dim, cfg.run_name),
               "encoder": {"model": model_ref, "pooling": "last", "normalize": True, "query_prefix": mcfg.query_prefix,
                           "passage_prefix": mcfg.passage_prefix, "max_length": mcfg.length, "batch_size": 32,
                           "device": "auto", "dtype": dtype}}
        config_path = run_dir / f"encoder_{cfg.run_name}.yaml"
        hint = f'evaluation.retrieval("{config_path}", translated={{T}})'  # builds the index if missing
        if index_db is not None:
            from .tasks.common import resolve

            taxonomy = resolve(cfg.task.taxonomy_file, cfg.project_root)
            say(f"export: building the index table {raw['table']} in {index_db}")
            report["index_table"] = _build_index(final_dir, raw, index_db, run.device, taxonomy)
    translated = getattr(cfg.task, "title_field", "title") == "title_en"
    hint = hint.replace("{T}", str(translated))
    storage.write(config_path, f"# From training run {cfg.run_name} (best step {state.get('best_step')}).\n"
                               f"# Evaluate on Shopify test: {hint}\n"
                  + yaml.safe_dump(raw, sort_keys=False, allow_unicode=True, width=1000))
    say(f"export: wrote {config_path.name} (model: {model_ref}) and summary.json\n  next: {hint}")
    return {"model_dir": final_dir, "model": model_ref, "config": config_path, **report,
            "best_step": state.get("best_step"), "best": state.get("best")}


def _verify(final_dir: Path, mcfg, inputs, ref: np.ndarray, device: torch.device, dtype: str) -> float:
    """Load the exported folder with the project's inference classes and compare."""
    if mcfg.kind == "reranker":
        from ..reranker import QwenReranker, RerankerConfig

        rr = QwenReranker(RerankerConfig(model=str(final_dir), instruction=mcfg.instruction, max_length=mcfg.length,
                                         device=str(device), dtype=dtype))
        out = rr.score(*inputs)
        del rr
    else:
        from ..encoders import EncoderConfig, load_encoder

        enc = load_encoder(EncoderConfig(model=str(final_dir), pooling="last", normalize=True,
                                         query_prefix=mcfg.query_prefix, passage_prefix=mcfg.passage_prefix,
                                         max_length=mcfg.length, device=str(device), dtype=dtype))
        out = enc.encode(list(inputs), kind="query")
        del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return _compare(mcfg.kind, ref, out)


def _push(final, run_dir: Path, repo: str) -> str:
    from .runtime import hf_token

    token = hf_token()
    final.backbone.push_to_hub(repo, private=True, token=token)
    final.tokenizer.push_to_hub(repo, private=True, token=token)
    return repo


def _upload_training_files(run_dir: Path, repo: str) -> None:
    from huggingface_hub import HfApi

    from .runtime import hf_token

    api = HfApi(token=hf_token())
    for name in ("summary.json", "history.jsonl", "checkpoint-a/run_config.json"):
        f = run_dir / name
        if f.exists():
            api.upload_file(path_or_fileobj=str(f), path_in_repo=f"training/{Path(name).name}", repo_id=repo,
                            repo_type="model")


def _build_index(final_dir: Path, raw: dict, db_dir: str | Path, device: torch.device, taxonomy: Path) -> str:
    """The exported embedder's taxonomy table, loaded from ``final_dir`` but fingerprinted with
    the yaml's model reference (the Hub repo if pushed), so ``evaluation.retrieval`` with that
    yaml finds and accepts it."""
    import lancedb

    from ..encoders import EncoderConfig, load_encoder
    from ..index.tables import IndexConfig, build_taxonomy_index, existing_tables

    enc = raw["encoder"]
    named = EncoderConfig(**enc)  # the fingerprint evaluation will compute from the yaml
    db = lancedb.connect(str(db_dir))
    if raw["table"] in existing_tables(db):
        head = db.open_table(raw["table"]).head(1).to_pylist()
        built_with = head[0].get("encoder") if head else None
        if built_with != named.name:
            raise FileExistsError(f"index table {raw['table']!r} already exists for another model ({built_with}): "
                                  "use a different run_name, or delete that table first")
    local = EncoderConfig(**{**enc, "model": str(final_dir), "device": str(device)})
    build_taxonomy_index(IndexConfig(named, raw["table"]), taxonomy, db_dir, overwrite=True, encoder=load_encoder(local))
    return raw["table"]
