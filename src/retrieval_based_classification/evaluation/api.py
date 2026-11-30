"""Notebook-friendly evaluation on Shopify test (or train), on top of ``metrics.py``: the same
metrics, predictions and result folders (``<root>/artifacts/eval/<table>/<dataset>/``) as the
retired ``rbc eval-retrieval`` / ``eval-rerank`` commands, so earlier results compare directly. Models load from the Hugging Face Hub (cached under ``HF_HOME``, e.g. on the
RunPod volume) or from a local folder::

    prepare_data()                                                # taxonomy, labelled rows, translations
    emb = embedder("swu612/rbc-qwen3-emb-full-en-masking-v1", size="0.6B", tag="full-llm-en-masking-v1")
    r = retrieval(emb, translated=True)                           # builds emb's index if missing
    print(r.summary())
    rr = reranking(emb, "swu612/rbc-qwen3-reranker-lora-en-v1", alphas=[1.0, 0.3], translated=True)
    print(rr.summary()); alpha_sweep(rr)                          # re-blend without the model
    compare_runs([r.table, rr.results[1]["table"]])

Anything that names an embedder accepts an ``IndexConfig``, a config yaml path (e.g.
``configs/encoder_full_en_masking_v1.yaml`` or a training run's ``encoder_<run>.yaml``), or an
``EmbeddingIndex``; rerankers accept a ``RerankerConfig``, a yaml path or a model id / folder.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import polars as pl

from ..data.product_text import DEFAULT_DESC_CHARS, check_mode
from ..encoders import QWEN3_QUERY_PREFIX, QWEN3_QUERY_PREFIX_TITLE_DESC, EncoderConfig
from ..index import EmbeddingIndex, IndexConfig, table_name
from ..index.tables import build_taxonomy_index, existing_tables, load_index_config
from ..paths import PROJECT_ROOT
from ..reranker import DEFAULT_INSTRUCTION, INSTRUCTION_TITLE_DESC, RerankerConfig
from .metrics import (
    DEFAULT_KS,
    RELATIONS,
    blend,
    compare,
    evaluate,
    evaluate_rerank,
    load_desc_translation_table,
    load_translation_table,
    run_table,
)
from .routing import ORACLE_SUFFIX, ROUTINGS, oracle_search

EMBED_DIMS = {"0.6B": 1024, "4B": 2560, "8B": 4096}
HF_DATA_REPO = "swu612/retrieval-based-classification"


@dataclass(frozen=True)
class Paths:
    """Where evaluation reads and writes, under the project folder (the volume copy on RunPod)."""

    root: Path = PROJECT_ROOT

    @property
    def taxonomy(self) -> Path:
        return self.root / "data" / "raw" / "google_product_taxonomy.txt"

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def translations(self) -> Path:
        return self.processed / "translations"

    @property
    def lancedb(self) -> Path:
        return self.root / "artifacts" / "lancedb"

    @property
    def eval_dir(self) -> Path:
        return self.root / "artifacts" / "eval"


def _paths(root) -> Paths:
    return root if isinstance(root, Paths) else Paths(Path(root) if root else PROJECT_ROOT)


# --- Data -----------------------------------------------------------------------------------


def prepare_data(root: str | Path | None = None, hf_data_repo: str | None = HF_DATA_REPO,
                 splits: tuple[str, ...] = ("test", "train"), translations: bool = True,
                 desc_translations: bool = True) -> dict:
    """Make sure evaluation's inputs are in the project folder: the GPC taxonomy, the labelled
    Shopify splits (``shopify_<split>_gpc.csv``), the title translations and (``desc_translations``)
    the title + description translations (``titles_desc_en.jsonl``, for ``text="title_desc"``;
    skipped with a note if the repo doesn't have them). Missing files come
    from ``hf_data_repo`` (configs/hf_data.yaml); labelled splits not in that repo are rebuilt
    from Shopify's public dataset (download + ``label_shopify``). Returns what was done."""
    p = _paths(root)
    done: dict[str, list[str]] = {"present": [], "downloaded": [], "labelled": []}
    wanted = ["taxonomy", *[f"shopify_{s}_gpc" for s in splits], *(["translations"] if translations else [])]
    local = {"taxonomy": p.taxonomy, "translations": p.translations / "titles_en.jsonl",
             **{f"shopify_{s}_gpc": p.processed / f"shopify_{s}_gpc.csv" for s in splits}}
    missing = [n for n in wanted if not local[n].exists()]
    done["present"] = [n for n in wanted if n not in missing]
    if missing and hf_data_repo:
        from ..data.hf_data import HFDataConfig, download

        cfg = HFDataConfig.from_yaml()
        for name in missing:
            try:
                download(cfg, [name], repo_id=hf_data_repo, root=p.root)
                done["downloaded"].append(name)
            except Exception as e:  # not in the repo (e.g. labelled splits never uploaded)
                if name.startswith("shopify_"):
                    continue
                raise FileNotFoundError(f"{name}: not in {p.root} and not downloadable from {hf_data_repo} "
                                        f"({type(e).__name__})") from e
    if desc_translations:
        desc_path = p.translations / "titles_desc_en.jsonl"
        if desc_path.exists():
            done["present"].append("translations[desc]")
        elif hf_data_repo:
            from ..data.hf_data import HFDataConfig, download

            try:
                download(HFDataConfig.from_yaml(), ["translations"], repo_id=hf_data_repo, root=p.root, tag="desc")
                done["downloaded"].append("translations[desc]")
            except Exception as e:  # not uploaded yet: only title + description runs need it
                done.setdefault("missing", []).append(f"translations[desc] ({type(e).__name__})")
    for s in splits:
        if not local[f"shopify_{s}_gpc"].exists():
            from ..data.shopify import download_shopify, label_split, load_gpc_index

            if not (p.raw / f"shopify_{s}.csv").exists():
                download_shopify([s], p.raw)
            label_split(s, load_gpc_index(p.taxonomy), p.raw, p.processed)
            done["labelled"].append(f"shopify_{s}_gpc")
    if not p.taxonomy.exists():
        raise FileNotFoundError(f"{p.taxonomy} missing (set hf_data_repo, or download it: data.hf_data.download_files(['taxonomy']))")
    return done


# --- Model references -----------------------------------------------------------------------


def embedder(model: str, size: str, tag: str, text: str = "title", dtype: str = "fp32", max_length: int | None = None,
             batch_size: int = 64, query_prefix: str | None = None, dim: int | None = None) -> IndexConfig:
    """An embedder by Hub id or folder, with the project's defaults (last-token pooling, the
    task instruction for ``text``) and its own table ``qwen3-embedding-<size>-<dim>D-<tag>``
    (``-title-desc`` appended for ``text="title_desc"``: its instruction differs, so it needs its
    own table, as configs/encoder_*title_desc.yaml). ``dtype`` is part of the fingerprint: keep
    fp32 to reuse tables built by the CLI."""
    check_mode(text)
    if text == "title_desc" and "desc" not in tag:
        tag = f"{tag}-title-desc"
    prefix = query_prefix or (QWEN3_QUERY_PREFIX_TITLE_DESC if text == "title_desc" else QWEN3_QUERY_PREFIX)
    cfg = EncoderConfig(model=model, pooling="last", normalize=True, query_prefix=prefix, passage_prefix="",
                        max_length=max_length or (256 if text == "title_desc" else 128), batch_size=batch_size,
                        device="auto", dtype=dtype)
    return IndexConfig(encoder=cfg, table=table_name(size, dim or EMBED_DIMS[size], tag))


def _index(spec, p: Paths) -> tuple[IndexConfig, object | None, Path]:
    """(config, encoder or None to load it, LanceDB dir) for any embedder reference."""
    if isinstance(spec, EmbeddingIndex):
        return spec.config, spec.encoder, spec.db_dir
    if isinstance(spec, IndexConfig):
        return spec, None, p.lancedb
    path = Path(spec)
    if not path.is_absolute() and not path.exists():
        path = p.root / path
    return load_index_config(path), None, p.lancedb


def ensure_index(spec, root: str | Path | None = None) -> IndexConfig:
    """Build the embedder's taxonomy table if it doesn't exist yet (embeds 5,595 categories)."""
    import lancedb

    p = _paths(root)
    cfg, encoder, db = _index(spec, p)
    if cfg.table not in existing_tables(lancedb.connect(str(db))):
        print(f"building index {cfg.table} ({cfg.encoder.model})")
        build_taxonomy_index(cfg, p.taxonomy, db, encoder=encoder)
    return cfg


def _reranker(spec, text: str, device: str | None, dtype: str | None, batch_size: int | None) -> RerankerConfig:
    if isinstance(spec, RerankerConfig):
        cfg = spec
    elif str(spec).endswith((".yaml", ".yml")):
        cfg = RerankerConfig.from_yaml(spec)
    else:  # a Hub id or a model folder, with the instruction for this text mode
        cfg = RerankerConfig(model=str(spec), instruction=INSTRUCTION_TITLE_DESC if text == "title_desc"
                             else DEFAULT_INSTRUCTION)
    if dtype == "auto":
        import torch

        dtype = "bf16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "fp32"
    overrides = {"device": device, "dtype": dtype, "batch_size": batch_size}
    return replace(cfg, **{k: v for k, v in overrides.items() if v is not None})


# --- Results --------------------------------------------------------------------------------


def _metric_keys(agg: dict) -> list[str]:
    return [k for k in agg if "@" in k and not k.startswith(("hier_precision", "hier_recall"))]


@dataclass
class RetrievalResult:
    metrics: dict

    @property
    def table(self) -> str:
        return self.metrics["table"]

    @property
    def output_dir(self) -> Path:
        return Path(self.metrics["output_dir"])

    def frame(self) -> pl.DataFrame:
        """One row: the overall metrics."""
        o = self.metrics["overall"]
        return pl.DataFrame([{"table": self.table, "n": o["n"], **{k: o[k] for k in _metric_keys(o)}}])

    def summary(self) -> str:
        m = self.metrics
        lines = [f"{m['dataset']} | {m['table']} | k={m['k']}" + (f" | sample {m['limit']}" if m.get("limit") else "")]
        lines.append(_line("overall", m["overall"]))
        lines.append("  top-1 vs gold: " + "  ".join(f"{k} {v:.1%}" for k, v in m["overall"]["top1_relation"].items()))
        for title, key in (("by gold levels", "by_gold_levels"), ("seen in Shopify train", "by_seen_in_train"),
                           ("by language", "by_language")):
            if key in m:
                lines.append(title)
                lines += [_line(g, agg) for g, agg in m[key].items()]
        lines.append(f"-> {m['output_dir']}")
        return "\n".join(lines)


def _line(name: str, agg: dict) -> str:
    return f"  {name:<28} n={agg['n']:<6} " + "  ".join(f"{k}={agg[k]:.3f}" for k in _metric_keys(agg))


@dataclass
class RerankResult:
    results: list[dict]                 # one metrics dict per alpha (evaluate_rerank)
    dataset: str = "shopify_test"
    root: Paths = field(default_factory=Paths)

    @property
    def table(self) -> str:
        """The alpha-1 (reranker only) run, the input for ``alpha_sweep``."""
        return next((m["table"] for m in self.results if m["alpha"] == 1.0), self.results[0]["table"])

    def frame(self) -> pl.DataFrame:
        """``embedding only`` plus one row per alpha."""
        first = self.results[0]
        emb = first["embedding_overall"]
        keys = _metric_keys(emb)
        rows = [{"run": "embedding only", **{k: emb[k] for k in keys}}]
        rows += [{"run": f"reranked a={m['alpha']:g}", **{k: m["overall"][k] for k in keys}} for m in self.results]
        return pl.DataFrame(rows)

    def summary(self) -> str:
        first = self.results[0]
        lines = [(f"{first['dataset']} | {first['embedding_table']} top-{first['shortlist_k']} "
                  f"({first['shortlist_source']}) -> {first['reranker']['model']}"),
                 f"  recall ceiling (gold in the top-{first['shortlist_k']}): {first['recall_ceiling']:.3f}"]
        with pl.Config(tbl_rows=50, tbl_cols=20, float_precision=3, tbl_hide_dataframe_shape=True,
                       tbl_hide_column_data_types=True):
            lines.append(str(self.frame()))
        for m in self.results:
            rel = m["overall"]["top1_relation"]
            lines.append(f"  top-1 vs gold (a={m['alpha']:g}): " + "  ".join(f"{r} {rel[r]:.1%}" for r in RELATIONS))
        lines += [f"  -> {m['output_dir']}" for m in self.results]
        return "\n".join(lines)


# --- Evaluations ----------------------------------------------------------------------------


def sample_suffix(limit: int | None, seed: int = 0) -> str:
    """Results-folder suffix for a sampled run (``-sample1000``, ``-sample1000-seed3``), so a
    sample never replaces the full run of the same model."""
    if not limit:
        return ""
    return f"-sample{limit}" + (f"-seed{seed}" if seed else "")


def _free_gpu() -> None:
    """Release models loaded by an evaluation before the next one loads (big rerankers)."""
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _translations(translated: bool, p: Paths):
    return load_translation_table(p.translations) if translated else None


def _desc_translations(translated: bool, text: str, p: Paths):
    """English titles + descriptions (``titles_desc_en.jsonl``) for translated title + description runs."""
    return load_desc_translation_table(p.translations) if translated and text == "title_desc" else None


def retrieval(index, dataset: str = "shopify_test", translated: bool = True, text: str = "title",
              desc_chars: int = DEFAULT_DESC_CHARS, limit: int | None = None, seed: int = 0,
              ks=DEFAULT_KS, root: str | Path | None = None, build_index: bool = True,
              routing: str | None = None) -> RetrievalResult:
    """Title (or title + description) -> category retrieval, scored with ``evaluation.metrics.evaluate``.
    Builds the embedder's index first if it's missing (``build_index``).

    ``routing="oracle"``: each title's gold top-level (L1) branch is ranked first (``evaluation.routing``),
    the upper bound of a two-stage lookup; results go to ``<table>[-en][-desc]-route-oracle-L1``."""
    if routing is not None and routing not in ROUTINGS:
        raise ValueError(f"routing must be None or one of {ROUTINGS}, got {routing!r}")
    p = _paths(root)
    cfg, encoder, db = _index(index, p)
    if build_index:
        ensure_index(index, p)
    route = {}
    if routing == "oracle":
        route = {"search": oracle_search(cfg, db, encoder),
                 "extra": {"routing": {"method": "oracle", "level": 1, "index_table": cfg.table}}}
    m = evaluate(dataset, cfg, ks, p.taxonomy, db, p.processed, p.eval_dir, limit, seed, encoder=encoder,
                 translations=_translations(translated, p), desc_translations=_desc_translations(translated, text, p),
                 table_suffix=(ORACLE_SUFFIX if routing == "oracle" else "") + sample_suffix(limit, seed), text=text,
                 desc_chars=desc_chars, **route)
    _free_gpu()
    return RetrievalResult(m)


def reranking(index, reranker, dataset: str = "shopify_test", translated: bool = True, text: str = "title",
              desc_chars: int = DEFAULT_DESC_CHARS, alphas=(1.0, 0.7, 0.5, 0.3), k: int = 20,
              limit: int | None = None, seed: int = 0, device: str | None = None, dtype: str | None = "auto",
              batch_size: int | None = 64, root: str | Path | None = None, reranker_model=None) -> RerankResult:
    """Rerank the embedder's top ``k`` with a cross-encoder, scored with ``evaluation.metrics.evaluate_rerank``.
    Shortlists come from the embedder's saved retrieval run of the same rows (run
    ``retrieval`` first; otherwise they're searched here). ``dtype="auto"``: bf16 on a GPU
    that supports it. ``reranker_model`` passes an already loaded reranker (tests)."""
    p = _paths(root)
    cfg, encoder, db = _index(index, p)
    rcfg = _reranker(reranker, text, device, dtype, batch_size)
    results = evaluate_rerank(dataset, cfg, rcfg, k, list(alphas), p.taxonomy, db, p.processed, p.eval_dir, limit,
                              seed, encoder=encoder, reranker=reranker_model,
                              translations=_translations(translated, p),
                              desc_translations=_desc_translations(translated, text, p), text=text, desc_chars=desc_chars,
                              table_suffix=sample_suffix(limit, seed))
    _free_gpu()
    return RerankResult(results, dataset, p)


def alpha_sweep(run: RerankResult | str, dataset: str | None = None, norms=("none", "minmax"),
                alphas=None, root: str | Path | None = None) -> pl.DataFrame:
    """Re-blend a saved rerank run (``alpha * P(yes) + (1 - alpha) * cosine``) for many alphas,
    without the model. Picking alpha on test rows makes that row optimistic."""
    p = run.root if isinstance(run, RerankResult) else _paths(root)
    table = run.table if isinstance(run, RerankResult) else run
    dataset = dataset or (run.dataset if isinstance(run, RerankResult) else "shopify_test")
    alphas = alphas or [round(i / 10, 1) for i in range(11)]
    rows = []
    for norm in norms:
        r = blend(table, dataset, alphas, norm, p.taxonomy, p.eval_dir)
        for a, m in r["results"].items():
            rows.append({"norm": norm, "alpha": a, **{k: m[k] for k in _metric_keys(m)},
                         "ancestor": m["top1_relation"]["ancestor"], "descendant": m["top1_relation"]["descendant"]})
    return pl.DataFrame(rows)


def compare_runs(tables: list[str], dataset: str = "shopify_test", root: str | Path | None = None) -> pl.DataFrame:
    """Saved runs side by side on the rows they all share (``evaluation.metrics.compare``)."""
    p = _paths(root)
    r = compare(tables, dataset, p.taxonomy, p.eval_dir)
    rows = [{"table": t, "n": r["n"], **{k: m[k] for k in _metric_keys(m)}} for t, m in r["metrics"].items()]
    return pl.DataFrame(rows)


def retrieval_run_table(index, translated: bool = True, text: str = "title", root=None, limit: int | None = None,
                        seed: int = 0) -> str:
    """The results folder name a retrieval run of this embedder writes
    (``<table>[-en][-desc][-sample<N>]``)."""
    cfg, _, _ = _index(index, _paths(root))
    return run_table(cfg.table, translated, text) + sample_suffix(limit, seed)
