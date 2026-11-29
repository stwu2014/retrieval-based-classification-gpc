"""Per-embedder LanceDB indexes: build from a trainable model or saved weights, search,
exact top-k, the fingerprint guard, and a config the CLI can load. Tiny random Qwen3 model,
small taxonomy, CPU."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from test_training_models import _tiny  # tests/ is on sys.path (rootdir import mode)

from retrieval_based_classification.index import (
    EmbeddingIndex,
    list_indexes,
    load_index_config,
    search_categories,
    sql_in,
    table_name,
)
from retrieval_based_classification.training import ModelConfig, build_model

TAX = """\
# Google_Product_Taxonomy_Version: 2021-09-21
1 - Animals & Pet Supplies
2 - Animals & Pet Supplies > Pet Supplies
3 - Animals & Pet Supplies > Pet Supplies > Dog Beds
4 - Animals & Pet Supplies > Pet Supplies > Cat Supplies
5 - Apparel & Accessories
6 - Apparel & Accessories > Socks
7 - Electronics
8 - Electronics > Cables
"""
TITLES = ["Orthopedic dog bed XL", "Merino hiking socks", "USB-C cable 2m"]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return _tiny("embedding", tmp_path_factory.mktemp("emb"))


@pytest.fixture
def tax(tmp_path):
    p = tmp_path / "taxonomy.txt"
    p.write_text(TAX, encoding="utf-8")
    return p


def model(tiny, seed=0):
    m = build_model(ModelConfig("embedding", model=tiny, method="full", grad_checkpointing=False), device="cpu")
    if seed:
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.05 * torch.randn_like(p, generator=torch.Generator().manual_seed(seed)))
    return m


def test_build_needs_a_size_when_the_encoder_has_none(tiny, tax, tmp_path):
    enc = model(tiny).as_encoder("x")
    del enc.size
    with pytest.raises(ValueError, match="size="):
        EmbeddingIndex.build(enc, tag="t", db_dir=tmp_path / "db", taxonomy=tax)
    assert EmbeddingIndex.build(enc, tag="t", db_dir=tmp_path / "db", taxonomy=tax, size="0.6B").table.endswith("-t")


def test_table_names():
    assert table_name("4B", 2560, "lora-en-v2") == "qwen3-embedding-4B-2560D-lora-en-v2"
    for bad in ("", "a b", "a/b", "it's"):
        with pytest.raises(ValueError):
            table_name("0.6B", 1024, bad)


def test_build_search_and_topk_agree(tiny, tax, tmp_path):
    m = model(tiny)
    idx = EmbeddingIndex.build(m.as_encoder("tiny@base"), tag="base", db_dir=tmp_path / "db", taxonomy=tax)
    assert idx.table == "qwen3-embedding-0.6B-32D-base" and len(idx) == 8 and "32D" in repr(idx)
    assert m.training  # encoding put it back in train mode

    ids, vec = idx.category_vectors()
    enc = idx.encoder.encode(["Electronics > Cables"], kind="passage")
    assert np.allclose(vec[ids.tolist().index(8)].numpy(), enc[0], atol=1e-6)  # the stored vector

    hits = idx.search(TITLES, k=3)
    top_ids, scores = idx.topk(idx.encode_queries(TITLES), k=3)
    assert [[h["id"] for h in row] for row in hits] == top_ids.tolist()  # both exact
    assert np.allclose(1 - np.array([[h["_distance"] for h in row] for row in hits]), scores, atol=1e-5)
    assert (np.diff(scores, axis=1) <= 1e-7).all()  # best first

    branch = idx.search(TITLES, k=8, where=sql_in("l1", ["Electronics"]))
    assert all({h["id"] for h in row} <= {7, 8} for row in branch)  # l1 prefilter works


def test_each_embedder_gets_its_own_table_and_the_guard_holds(tiny, tax, tmp_path):
    db = tmp_path / "db"
    a = EmbeddingIndex.build(model(tiny).as_encoder("tiny@base"), tag="base", db_dir=db, taxonomy=tax)
    trained = model(tiny, seed=7)  # different weights, like a fine-tuned run
    b = EmbeddingIndex.build(trained.as_encoder("tiny@step300"), tag="ft", db_dir=db, taxonomy=tax)
    assert list_indexes(db) == ["qwen3-embedding-0.6B-32D-base", "qwen3-embedding-0.6B-32D-ft"]
    assert a.encoder.name != b.encoder.name
    assert not np.allclose(a.category_vectors()[1], b.category_vectors()[1])

    with pytest.raises(ValueError, match="different weights or settings"):
        EmbeddingIndex.open(db, a.table, encoder=b.encoder)  # searching base with fine-tuned weights
    reopened = EmbeddingIndex.open(db, b.table, encoder=trained.as_encoder("tiny@step300"))
    assert reopened.search(TITLES[:1], k=2) == b.search(TITLES[:1], k=2)

    with pytest.raises(FileExistsError):
        EmbeddingIndex.build(trained.as_encoder("tiny@step300"), tag="ft", db_dir=db, taxonomy=tax)
    EmbeddingIndex.build(trained.as_encoder("tiny@step300"), tag="ft", db_dir=db, taxonomy=tax, overwrite=True)
    with pytest.raises(FileNotFoundError):
        EmbeddingIndex.open(db, "qwen3-embedding-0.6B-32D-nope", encoder=b.encoder)


def test_saved_weights_index_works_with_the_project_cli_code(tiny, tax, tmp_path):
    db = tmp_path / "db"
    idx = EmbeddingIndex.build_pretrained(tiny, size="0.6B", tag="saved", db_dir=db, taxonomy=tax, device="cpu")
    cfg_path = idx.write_config(tmp_path / "configs" / "encoder_tiny.yaml")
    cfg = load_index_config(cfg_path)  # what `rbc eval-retrieval --config` reads
    assert cfg.table == idx.table and cfg.encoder.name == idx.encoder.name
    hits = search_categories(TITLES, cfg, k=3, db_dir=db)  # the CLI's own search path (own model copy)
    mine = idx.search(TITLES, k=3)
    assert [[h["id"] for h in r] for r in hits] == [[h["id"] for h in r] for r in mine]
    assert np.allclose([[h["_distance"] for h in r] for r in hits], [[h["_distance"] for h in r] for r in mine],
                       atol=1e-5)

    # The trainable model with the same weights, in fp32, embeds exactly like the inference encoder.
    trainable = model(tiny).as_encoder(tiny, bf16=False)
    assert trainable.name == idx.encoder.name
    assert np.allclose(trainable.encode(TITLES, kind="query"), idx.encode_queries(TITLES), atol=1e-5)
