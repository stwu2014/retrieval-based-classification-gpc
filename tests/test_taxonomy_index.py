"""Taxonomy index: config loading, table contents, search. Uses a fake encoder and a temp
LanceDB directory, so no model is loaded and artifacts/lancedb isn't touched."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from retrieval_based_classification.encoders import EncoderConfig, l2_normalize
from retrieval_based_classification.taxonomy import iter_tree, parse_taxonomy
from retrieval_based_classification.index.tables import (
    ENCODER_CONFIG,
    IndexConfig,
    build_taxonomy_index,
    category_text,
    declared_dim,
    load_index_config,
    search_categories,
    taxonomy_version,
)

TAXONOMY = """\
# Google_Product_Taxonomy_Version: 2021-09-21
1 - Animals
2 - Animals > Pet Supplies
3 - Animals > Pet Supplies > Dog Beds
10 - Home
11 - Home > Bedding
"""

DIM = 16


class FakeEncoder:
    """Deterministic unit vectors from the text; a query equal to a category's path gets
    exactly that category's vector. Records what it was asked to encode."""

    def __init__(self, config: EncoderConfig):
        self.config = config
        self.dim = DIM
        self.calls: list[tuple[list[str], str]] = []

    def encode(self, texts, kind="passage", show_progress=None):
        self.calls.append((list(texts), kind))
        rows = []
        for t in texts:
            seed = int(hashlib.sha1(t.encode()).hexdigest()[:8], 16)
            rows.append(np.random.default_rng(seed).normal(size=DIM))
        return l2_normalize(np.array(rows, dtype=np.float32))


@pytest.fixture
def taxonomy(tmp_path):
    path = tmp_path / "taxonomy.txt"
    path.write_text(TAXONOMY, encoding="utf-8")
    return path


TABLE = "fake-model-16D-default"


@pytest.fixture
def cfg():
    return EncoderConfig(model="org/fake-model", pooling="last", query_prefix="Instruct: x\nQuery:")


@pytest.fixture
def index(cfg):
    return IndexConfig(encoder=cfg, table=TABLE)


def test_repo_config_loads():
    index = load_index_config(ENCODER_CONFIG)
    assert index.table == "qwen3-embedding-0.6B-1024D-default"
    cfg = index.encoder
    assert cfg.model == "Qwen/Qwen3-Embedding-0.6B"
    assert cfg.passage_prefix == ""  # categories are documents: no instruction
    assert cfg.query_prefix.startswith("Instruct: ") and cfg.query_prefix.endswith("\nQuery:")


def test_config_requires_table(tmp_path):
    path = tmp_path / "enc.yaml"
    path.write_text("encoder:\n  model: org/x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing table"):
        load_index_config(path)


def test_declared_dim():
    assert declared_dim("qwen3-embedding-0.6B-1024D-default") == 1024
    assert declared_dim("qwen3-embedding-0.6B-default") is None  # "6B" isn't a D


def test_category_text_and_version(taxonomy):
    cats = {c.id: c for c in iter_tree(parse_taxonomy(taxonomy))}
    assert category_text(cats[3]) == "Animals > Pet Supplies > Dog Beds"
    assert taxonomy_version(taxonomy) == "2021-09-21"


def test_build_index(tmp_path, taxonomy, cfg, index):
    import lancedb

    enc = FakeEncoder(cfg)
    name, rows = build_taxonomy_index(index, taxonomy, tmp_path / "db", encoder=enc)
    assert (name, rows) == (TABLE, 5)

    # Every category, embedded once, as passages (no instruction), by full path.
    [(texts, kind)] = enc.calls
    assert kind == "passage"
    assert "Animals > Pet Supplies > Dog Beds" in texts and len(texts) == 5

    table = lancedb.connect(str(tmp_path / "db")).open_table(name)
    rows_by_id = {r["id"]: r for r in table.to_arrow().to_pylist()}
    assert set(rows_by_id) == {1, 2, 3, 10, 11}
    dog = rows_by_id[3]
    assert (dog["name"], dog["depth"], dog["is_leaf"], dog["parent_id"]) == ("Dog Beds", 2, True, 2)
    assert rows_by_id[1]["parent_id"] is None and rows_by_id[1]["is_leaf"] is False
    assert dog["taxonomy_version"] == "2021-09-21"
    assert dog["encoder"] == cfg.name  # fingerprint of the encoder settings
    assert len(dog["vector"]) == DIM


def test_existing_table_needs_overwrite(tmp_path, taxonomy, cfg, index):
    db = tmp_path / "db"
    build_taxonomy_index(index, taxonomy, db, encoder=FakeEncoder(cfg))
    with pytest.raises(FileExistsError, match="overwrite"):
        build_taxonomy_index(index, taxonomy, db, encoder=FakeEncoder(cfg))
    _, rows = build_taxonomy_index(index, taxonomy, db, overwrite=True, encoder=FakeEncoder(cfg))
    assert rows == 5


def test_search(tmp_path, taxonomy, cfg, index):
    db = tmp_path / "db"
    build_taxonomy_index(index, taxonomy, db, encoder=FakeEncoder(cfg))

    enc = FakeEncoder(cfg)
    [hits] = search_categories(["Home > Bedding"], index, k=3, db_dir=db, encoder=enc)
    assert enc.calls == [(["Home > Bedding"], "query")]  # titles are embedded as queries
    assert len(hits) == 3
    assert hits[0]["id"] == 11 and hits[0]["_distance"] == pytest.approx(0, abs=1e-5)
    assert [h["_distance"] for h in hits] == sorted(h["_distance"] for h in hits)
    assert "vector" not in hits[0]


def test_search_needs_existing_table(tmp_path, taxonomy, cfg, index):
    build_taxonomy_index(index, taxonomy, tmp_path / "db", encoder=FakeEncoder(cfg))
    missing = IndexConfig(encoder=cfg, table="nope-16D")
    with pytest.raises(FileNotFoundError, match="build_taxonomy_index"):
        search_categories(["x"], missing, db_dir=tmp_path / "db", encoder=FakeEncoder(cfg))
    with pytest.raises(TypeError):
        search_categories("a title", index, db_dir=tmp_path / "db", encoder=FakeEncoder(cfg))


def test_search_refuses_table_built_with_other_encoder(tmp_path, taxonomy, cfg, index):
    build_taxonomy_index(index, taxonomy, tmp_path / "db", encoder=FakeEncoder(cfg))
    # Same table name, but the instruction changed since it was built.
    changed = EncoderConfig(model="org/fake-model", pooling="last", query_prefix="Instruct: other\nQuery:")
    stale = IndexConfig(encoder=changed, table=TABLE)
    with pytest.raises(ValueError, match="built with encoder"):
        search_categories(["x"], stale, db_dir=tmp_path / "db", encoder=FakeEncoder(changed))


def test_dim_in_table_name_is_checked(tmp_path, taxonomy, cfg):
    wrong = IndexConfig(encoder=cfg, table="fake-model-1024D-default")  # fake encoder is 16D
    with pytest.raises(ValueError, match="says 1024D but the encoder produces 16D"):
        build_taxonomy_index(wrong, taxonomy, tmp_path / "db", encoder=FakeEncoder(cfg))


def test_query_instruction_format():
    """Titles are embedded as the instruction followed directly by the title."""
    cfg = load_index_config(ENCODER_CONFIG).encoder
    title = "Yamaha YRGB-61 Great Bass Recorder"
    assert cfg.query_prefix + title == (
        "Instruct: Given an e-commerce product title or shopping search query, retrieve the "
        "Google Product Taxonomy category that best describes the product\n"
        "Query:Yamaha YRGB-61 Great Bass Recorder"
    )
