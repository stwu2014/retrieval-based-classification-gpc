"""Thin-notebook training end to end on CPU: RunConfig -> Run -> train -> resume -> plot ->
export (merge, inference check, config yaml, index). Tiny random Qwen3 models with the real
tokenizer, tiny data files."""

from __future__ import annotations

import json

import matplotlib
import pytest
import torch
from test_training_models import _tiny  # tests/ is on sys.path (rootdir import mode)

from retrieval_based_classification.training import (
    EmbedTask,
    EmbedTaskConfig,
    LoopConfig,
    ModelConfig,
    RerankTask,
    RerankTaskConfig,
    Run,
    RunConfig,
    summary_table,
)

matplotlib.use("Agg")

TAX = """\
# Google_Product_Taxonomy_Version: 2021-09-21
1 - Animals
2 - Animals > Pet Supplies
3 - Animals > Pet Supplies > Dog Beds
4 - Animals > Pet Supplies > Cat Beds
5 - Animals > Pet Supplies > Bird Cages
6 - Animals > Live Animals
10 - Home
11 - Home > Bedding
12 - Home > Decor
13 - Home > Decor > Clocks
20 - Electronics
21 - Electronics > Cables
"""
PATH = {1: "Animals", 2: "Animals > Pet Supplies", 3: "Animals > Pet Supplies > Dog Beds",
        4: "Animals > Pet Supplies > Cat Beds", 5: "Animals > Pet Supplies > Bird Cages", 6: "Animals > Live Animals",
        10: "Home", 11: "Home > Bedding", 12: "Home > Decor", 13: "Home > Decor > Clocks", 20: "Electronics",
        21: "Electronics > Cables"}
ITEMS = [("orthopedic dog bed", 3), ("cat bed cushion", 4), ("parrot cage", 5), ("duvet cover", 11),
         ("wall clock", 13), ("usb cable", 21), ("goldfish", 6), ("pillow case", 11)]


@pytest.fixture(scope="module")
def tiny_rr(tmp_path_factory):
    return _tiny("reranker", tmp_path_factory.mktemp("rr"))


@pytest.fixture(scope="module")
def tiny_emb(tmp_path_factory):
    return _tiny("embedding", tmp_path_factory.mktemp("emb"))


@pytest.fixture
def data(tmp_path):
    root = tmp_path / "project"
    (root / "data").mkdir(parents=True)
    (root / "data" / "taxonomy.txt").write_text(TAX, encoding="utf-8")

    def group(i, title, gold):
        negs = [c for c in PATH if c != gold and not PATH[gold].startswith(PATH[c])][:5]
        return {"title_en": f"{title} {i}", "title": f"{title} {i}", "gold_id": gold, "gold_path": PATH[gold],
                "gold_rank": {"qwen3-embedding-0.6B-1024D-ft": 1 + i % 3},
                "negatives": [{"id": c, "path": PATH[c], "source": "retriever" if k < 3 else "easy",
                               "rank": {"qwen3-embedding-0.6B-1024D-ft": k + 2}} for k, c in enumerate(negs)]}

    groups = [group(i, t, g) for i in range(2) for t, g in ITEMS]
    (root / "data" / "train_groups.jsonl").write_text("".join(json.dumps(g) + "\n" for g in groups[:12]))
    (root / "data" / "val_groups.jsonl").write_text("".join(json.dumps(g) + "\n" for g in groups[12:]))

    rows = []
    for i in range(3):
        for j, (t, g) in enumerate(ITEMS):
            sib = [c for c in PATH if PATH[c].rsplit(" > ", 1)[0] == PATH[g].rsplit(" > ", 1)[0] and c != g]
            rows.append({"row_id": len(rows), "title": f"{t} {i}", "title_en": f"{t} {i}", "label_id": g,
                         "levels_dropped": j % 2, "neg": {"s": sib, "c": [], "x": [21 if g != 21 else 13]}})
    (root / "data" / "negatives.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return root


def rerank_cfg(tiny_rr, root, epochs=2, **kw):
    return RunConfig(
        "rr-lora-test",
        ModelConfig("reranker", model=tiny_rr, method="lora", grad_checkpointing=False),
        RerankTaskConfig(train_file="data/train_groups.jsonl", val_file="data/val_groups.jsonl", group_size=4,
                         groups_per_batch=2, val_limit=None, eval_batch_size=8),
        LoopConfig(epochs=epochs, grad_accum=2, eval_every=2, save_every=2, log_every=1),
        root=str(root), out_dir="runs", **kw)


def test_config_rules(tiny_rr, data):
    with pytest.raises(TypeError, match="RerankTaskConfig"):
        RunConfig("x", ModelConfig("reranker"), EmbedTaskConfig())
    with pytest.raises(ValueError, match="select_metric"):
        RunConfig("x", ModelConfig("embedding"), EmbedTaskConfig(), LoopConfig(select_metric="mrr"))
    with pytest.raises(ValueError, match="run_name"):
        RunConfig("a b", ModelConfig("reranker"), RerankTaskConfig())
    cfg = rerank_cfg(tiny_rr, data)
    flat = cfg.to_dict()
    assert flat["loop.epochs"] == 2 and flat["model.method"] == "lora" and flat["learning_rate"] == 1e-4
    assert cfg.run_dir == data / "runs" / "rr-lora-test"
    json.dumps(flat)  # JSON-friendly


def test_reranker_lora_run_train_resume_export(tiny_rr, data):
    run = Run(rerank_cfg(tiny_rr, data), device="cpu")
    assert "6 train groups" not in run.summary() and "12 train groups" in run.summary()
    assert run.total_steps == 6  # 12 groups / 2 per pass = 6 passes / 2 accum = 3 steps x 2 epochs
    state = run.train(progress=False)
    assert state.step == 6 and state.best is not None and (run.run_dir / "best_adapter").exists()
    val = [json.loads(line) for line in (run.run_dir / "history.jsonl").read_text().splitlines()
           if json.loads(line)["kind"] == "val"]
    assert [v["step"] for v in val] == [0, 2, 4, 6]
    assert {"acc@1", "mrr", "top1_ancestor", "p_yes_gold", "emb_acc@1_ft"} <= set(val[0])
    assert "best = step" in summary_table(run.run_dir, "acc@1")
    assert run.plot() is not None

    # A new session with more epochs resumes; a changed learning rate is refused.
    more = Run(rerank_cfg(tiny_rr, data, epochs=3), device="cpu")
    assert more.train(progress=False).step == 9
    with pytest.raises(RuntimeError, match="learning_rate"):
        Run(rerank_cfg(tiny_rr, data, epochs=3, lr=1e-3), device="cpu").train(progress=False)

    out = more.export(verify=True)
    assert out["merge_diff"] < 1e-3 and out["inference_diff"] < 1e-3  # same P(yes) as QwenReranker
    names = {f.name for f in out["model_dir"].iterdir()}
    assert "model.safetensors" in names and "tokenizer.json" in names and "adapter_model.safetensors" not in names
    from retrieval_based_classification.reranker import RerankerConfig

    rc = RerankerConfig.from_yaml(out["config"])
    assert rc.model == str(out["model_dir"]) and rc.instruction == more.cfg.model.instruction
    summary = json.loads((more.run_dir / "summary.json").read_text())
    assert summary["best_step"] == out["best_step"] and summary["config"]["loop.epochs"] == 3

    log = (more.run_dir / "train.log").read_text()
    for expected in ("starting a new run", "[baseline]", "[val step 2]", "done: best acc@1", "resuming at step 6",
                     "run rr-lora-test", "export: loading the best weights", "export: merged the LoRA adapter",
                     "export: saved", "export: inference check difference", "export: wrote reranker_rr-lora-test.yaml"):
        assert expected in log, expected
    assert log.splitlines()[0][:2] == "20"  # timestamped


def test_embedder_full_run_with_index(tiny_emb, data, tmp_path):
    cfg = RunConfig(
        "emb-full-test",
        ModelConfig("embedding", model=tiny_emb, method="full", grad_checkpointing=False),
        EmbedTaskConfig(negatives_file="data/negatives.jsonl", taxonomy_file="data/taxonomy.txt", batch_size=4,
                        val_fraction=0.25, eval_batch_size=8),
        LoopConfig(epochs=1, eval_every=2, save_every=2, log_every=1, select_metric="mrr@10"),
        root=str(data), out_dir="runs")
    run = Run(cfg, device="cpu")
    state = run.train(progress=False)
    assert state.step == 5 and (run.run_dir / "model" / "model.safetensors").exists()  # best weights for full
    train_lines = [json.loads(line) for line in (run.run_dir / "history.jsonl").read_text().splitlines()
                   if json.loads(line)["kind"] == "train"]
    assert any(k.startswith("src_") for k in train_lines[0])  # hard-negative sources logged

    out = run.export(verify=True, index_db=tmp_path / "db")
    assert out["inference_diff"] < 1e-4  # same vectors as TorchEncoder
    from retrieval_based_classification.index import (
        load_index_config,
        search_categories,
    )

    ic = load_index_config(out["config"])
    assert ic.table == out["index_table"] == "qwen3-embedding-0.6B-32D-emb-full-test"
    hits = search_categories(["usb cable"], ic, k=3, db_dir=tmp_path / "db")  # the CLI's search path
    assert len(hits[0]) == 3


def test_embedder_batches_masks_and_determinism(data):
    task = EmbedTask(EmbedTaskConfig(negatives_file="data/negatives.jsonl", taxonomy_file="data/taxonomy.txt",
                                     batch_size=8, val_fraction=0.25), root=data)
    batch = task.batches(0)[0]
    a, b = task.build_batch(batch, 0, 0), task.build_batch(batch, 0, 0)
    assert a["cand_ids"] == b["cand_ids"] and torch.equal(a["mask"], b["mask"])  # same negatives on resume
    tax = task.tax
    for i, row in enumerate(batch):
        for j, c in enumerate(a["cand_ids"]):
            if a["mask"][i, j]:
                assert tax.related(row["gold"], c) and c != row["gold"]
                if row["exact"]:
                    assert tax.is_descendant(c, row["gold"])  # one-sided: ancestors stay negatives
    exact = [r for r in batch if r["exact"]]
    if exact:  # the parent of an exact gold is a candidate (ancestor negative)
        assert tax.ancestors(exact[0]["gold"], 1)[0] in a["cand_ids"]


def test_rerank_task_validation_counts(data):
    task = RerankTask(RerankTaskConfig(train_file="data/train_groups.jsonl", val_file="data/val_groups.jsonl",
                                       group_size=4, val_limit=None), root=data)
    assert len(task.batches(0)) == 3 and task.batches(0) == task.batches(0) != task.batches(1)
    qs, ds = task.check_pairs(2)
    assert len(qs) == len(ds) == 8 and ds[0] == task.val_groups[0]["gold_path"]
    with pytest.raises(FileNotFoundError, match="hf_data_repo"):
        RerankTask(RerankTaskConfig(train_file="data/missing.jsonl"), root=data)


def test_progress_bars_and_printed_summaries(tiny_rr, tiny_emb, data, capsys):
    cfg = rerank_cfg(tiny_rr, data, epochs=1)
    run = Run(cfg, device="cpu")  # prints its summary
    assert "run rr-lora-test" in capsys.readouterr().out
    run.train(progress=True)  # train bar + validation bars (8 pairs per pass -> several batches)
    err = capsys.readouterr().err
    assert "train" in err and "validate" in err

    emb = RunConfig("emb-bars", ModelConfig("embedding", model=tiny_emb, method="lora", grad_checkpointing=False),
                    EmbedTaskConfig(negatives_file="data/negatives.jsonl", taxonomy_file="data/taxonomy.txt",
                                    batch_size=4, val_fraction=0.25, eval_batch_size=4),
                    LoopConfig(epochs=1, eval_every=100, save_every=100, select_metric="mrr@10"),
                    root=str(data), out_dir="runs")
    Run(emb, device="cpu", verbose=False).train(progress=True)
    assert "validate: categories" in capsys.readouterr().err


def test_description_field_selects_the_description_text(data):
    rows = [json.loads(line) for line in (data / "data" / "negatives.jsonl").read_text().splitlines()]
    for r in rows:
        r["description"], r["description_en"] = "Original Beschreibung", "English description"
    (data / "data" / "negatives_desc_en.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    task = EmbedTask(EmbedTaskConfig(negatives_file="data/negatives_desc_en.jsonl", taxonomy_file="data/taxonomy.txt",
                                     text="title_desc", description_field="description_en", batch_size=4,
                                     val_fraction=0.25), root=data)
    assert all(r["title"].endswith("\nDescription: English description") for r in task.train_rows)
    with pytest.raises(ValueError, match="description_fr"):
        EmbedTask(EmbedTaskConfig(negatives_file="data/negatives_desc_en.jsonl", taxonomy_file="data/taxonomy.txt",
                                  text="title_desc", description_field="description_fr"), root=data)

    groups = [json.loads(line) for line in (data / "data" / "val_groups.jsonl").read_text().splitlines()]
    for g in groups:
        g["description_en"] = "English description"
    (data / "data" / "val_desc.jsonl").write_text("".join(json.dumps(g) + "\n" for g in groups))
    rr = RerankTask(RerankTaskConfig(train_file="data/val_desc.jsonl", val_file="data/val_desc.jsonl", text="title_desc",
                                     description_field="description_en", val_limit=None), root=data)
    assert rr.train_groups[0]["title"].endswith("\nDescription: English description")


def test_export_index_never_replaces_another_models_table(tiny_emb, data, tmp_path):
    from retrieval_based_classification.index import EmbeddingIndex
    from retrieval_based_classification.training import ModelConfig as MC
    from retrieval_based_classification.training import build_model

    db = tmp_path / "db"
    other = build_model(MC("embedding", model=tiny_emb, method="full", grad_checkpointing=False), device="cpu")
    EmbeddingIndex.build(other.as_encoder("someone-else"), tag="emb-taken", db_dir=db, taxonomy=data / "data/taxonomy.txt")
    cfg = RunConfig("emb-taken", ModelConfig("embedding", model=tiny_emb, method="full", grad_checkpointing=False),
                    EmbedTaskConfig(negatives_file="data/negatives.jsonl", taxonomy_file="data/taxonomy.txt", batch_size=4,
                                    val_fraction=0.25),
                    LoopConfig(epochs=1, eval_every=100, save_every=100, select_metric="mrr@10"), root=str(data), out_dir="runs")
    run = Run(cfg, device="cpu", verbose=False)
    run.train(progress=False)
    with pytest.raises(FileExistsError, match="another model"):
        run.export(verify=False, index_db=db)
