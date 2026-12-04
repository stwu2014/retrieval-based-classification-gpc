from __future__ import annotations

from pathlib import Path

import polars as pl
import typer

from .data.shopify import SHOPIFY_CONFIG
from .paths import ARTIFACTS_DIR, CONFIGS_DIR, DATA_PROCESSED, DATA_RAW, LANCEDB_DIR

GPC_TXT = DATA_RAW / "google_product_taxonomy.txt"
NEGATIVES_YAML = CONFIGS_DIR / "negatives.yaml"
NEGATIVES_OUT = DATA_PROCESSED / "negatives"
TAXONOMY_TREE_TXT = DATA_PROCESSED / "taxonomy_tree.txt"
TAXONOMY_L1_TXT = DATA_PROCESSED / "taxonomy_l1_l2.txt"
ENCODER_YAML = CONFIGS_DIR / "encoder.yaml"
TRANSLATE_YAML = CONFIGS_DIR / "translate.yaml"
TRANSLATE_OUT = DATA_PROCESSED / "translations"
HF_DATA_YAML = CONFIGS_DIR / "hf_data.yaml"
RERANKER_YAML = CONFIGS_DIR / "reranker.yaml"

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main():
    """Retrieval-based classification CLI."""
    # Having a callback keeps `rbc <command>` working while there's only one command.


@app.command()
def format_taxonomy(
    src: Path = typer.Option(DATA_RAW / "google_product_taxonomy.txt", help="Raw taxonomy file."),
    out: Path | None = typer.Option(
        None, help=f"Where to write it. Default: {TAXONOMY_TREE_TXT.name}, or {TAXONOMY_L1_TXT.name} with --l1."
    ),
    max_depth: int | None = typer.Option(None, help="0 = top level only, 1 = plus children, ..."),
    l1: bool = typer.Option(
        False, "--l1", help="Condensed format instead: one line per top-level category with its L2 children."
    ),
    stdout: bool = typer.Option(False, "--stdout", help="Print instead of writing a file."),
):
    """Format the raw Google Product Taxonomy as an indented tree (`*` = leaf), or as a condensed
    L1 + L2 list with `--l1`."""
    from .taxonomy import format_l1_summary, format_tree, iter_tree, parse_taxonomy

    if l1 and max_depth is not None:
        raise typer.BadParameter("--max-depth doesn't apply to --l1")
    roots = parse_taxonomy(src)
    text = format_l1_summary(roots) if l1 else format_tree(roots, max_depth=max_depth)
    out = out or (TAXONOMY_L1_TXT if l1 else TAXONOMY_TREE_TXT)

    if stdout:
        typer.echo(text, nl=False)
        return

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")

    cats = list(iter_tree(roots))
    n_leaves = sum(c.is_leaf for c in cats)
    typer.echo(f"{len(cats)} categories ({n_leaves} leaves, {len(roots)} top-level) -> {out}")


@app.command()
def download_shopify(
    split: list[str] | None = typer.Option(None, help="Split(s) to download; repeatable. Default: all in config."),
    config: Path = typer.Option(SHOPIFY_CONFIG, help="Dataset config (repo, splits, columns)."),
    out_dir: Path = typer.Option(DATA_RAW, help="Directory for the CSV files."),
):
    """Download Shopify/product-catalogue (text only, no images) to CSV in data/raw/."""
    from .data import DatasetConfig, download_dataset

    cfg = DatasetConfig.from_yaml(config)
    for name, path in download_dataset(cfg, splits=split, out_dir=out_dir).items():
        size_mb = path.stat().st_size / 1e6
        typer.echo(f"{name}: {path} ({size_mb:.1f} MB)")


@app.command()
def map_shopify_gpc(
    split: list[str] | None = typer.Option(None, help="Split(s) to map; repeatable. Default: all in config."),
    taxonomy: Path = typer.Option(DATA_RAW / "google_product_taxonomy.txt", help="Raw GPC taxonomy file."),
    raw_dir: Path = typer.Option(DATA_RAW, help="Directory with the downloaded Shopify CSVs."),
    out_dir: Path = typer.Option(DATA_PROCESSED, help="Where to write the mapped CSVs."),
):
    """Map Shopify ground-truth labels onto GPC; writes shopify_{split}_gpc.csv."""
    from .data.shopify import label_shopify

    for report in label_shopify(split, taxonomy, raw_dir, out_dir).values():
        typer.echo(report.summary())


@app.command()
def negatives_preview(
    split: str = typer.Option("train", help="Shopify split."),
    config: Path = typer.Option(NEGATIVES_YAML, help="Negatives config."),
    taxonomy: Path = typer.Option(GPC_TXT, help="Raw GPC taxonomy file."),
    tree: Path = typer.Option(TAXONOMY_TREE_TXT, help="Taxonomy tree sent in the prompt (from `rbc format-taxonomy`)."),
    out_dir: Path = typer.Option(NEGATIVES_OUT, help="Negatives output directory."),
    limit: int | None = typer.Option(None, help="Preview a seeded sample of this many rows."),
    seed: int = typer.Option(0, help="Sample seed (with --limit)."),
    write_sample: Path | None = typer.Option(None, help="Write the first call's request as JSON here."),
):
    """Show what `negatives-run` would send, without calling the API."""
    import json

    from .negatives import NegativesConfig
    from .negatives.generate import (
        chunk_rows,
        load_system_prompt,
        select_rows,
        user_message_for,
    )
    from .negatives.openai_client import OpenAINegativesClient

    cfg = NegativesConfig.from_yaml(config)
    rows = select_rows(split, out_dir, DATA_PROCESSED, limit, seed)
    groups = chunk_rows(rows, cfg.rows_per_request)
    system_prompt = load_system_prompt(taxonomy, tree)

    typer.echo(f"model={cfg.model} reasoning_effort={cfg.reasoning_effort} rows_per_request={cfg.rows_per_request}")
    typer.echo(f"system prompt: {len(system_prompt):,} chars (~{len(system_prompt) // 4:,} tokens, rough)")
    typer.echo(f"{rows.height:,} rows to do -> {len(groups):,} calls, {cfg.concurrency} at a time")
    if groups:
        user = user_message_for(groups[0])
        typer.echo("\nfirst user message:\n" + user)
        if write_sample:
            # client=object() so no OpenAI client (or API key) is needed to build the request.
            kwargs = OpenAINegativesClient(
                cfg.model, cfg.max_output_tokens, cfg.reasoning_effort, cfg.prompt_cache_key, cfg.store, client=object()
            ).request_kwargs(system_prompt, user)
            write_sample.write_text(json.dumps(kwargs, indent=1, ensure_ascii=False), encoding="utf-8")
            typer.echo(f"\nwrote first request -> {write_sample}")


@app.command()
def negatives_run(
    split: str = typer.Option("train", help="Shopify split."),
    config: Path = typer.Option(NEGATIVES_YAML, help="Negatives config."),
    taxonomy: Path = typer.Option(GPC_TXT, help="Raw GPC taxonomy file."),
    tree: Path = typer.Option(TAXONOMY_TREE_TXT, help="Taxonomy tree sent in the prompt (from `rbc format-taxonomy`)."),
    out_dir: Path = typer.Option(NEGATIVES_OUT, help="Negatives output directory."),
    limit: int | None = typer.Option(None, help="Only label a seeded sample of this many rows (pilot runs)."),
    seed: int = typer.Option(0, help="Sample seed (with --limit)."),
    yes: bool = typer.Option(False, "--yes", help="Skip the confirmation prompt."),
):
    """Label rows without negatives via the OpenAI API (billed). Re-run to resume or retry failures."""
    import json

    from .negatives import NegativesConfig, run
    from .negatives.generate import negatives_summary, paths_for, select_rows

    cfg = NegativesConfig.from_yaml(config)
    n = select_rows(split, out_dir, DATA_PROCESSED, limit, seed).height
    if n == 0:
        typer.echo("nothing to do")
        return
    n_calls = -(-n // cfg.rows_per_request)
    if not yes:
        typer.confirm(f"Label {n:,} rows in {n_calls:,} calls to {cfg.model}?", abort=True)

    def progress(done: int, total: int) -> None:
        if done % 50 == 0 or done == total:
            typer.echo(f"{done:,}/{total:,} calls")

    report = run(split, cfg, taxonomy, tree, out_dir, DATA_PROCESSED, limit, seed, on_progress=progress)
    for key in ("summary", "usage", "issues"):
        typer.echo(f"{key}: {json.dumps(report[key], sort_keys=True)}")
    typer.echo(f"coverage: {json.dumps(negatives_summary(paths_for(split, out_dir)['negatives'], cfg.per_type))}")
    if report["summary"].get("interrupted"):
        typer.echo("interrupted: queued calls cancelled, in-flight results saved. Re-run to continue.")
        raise typer.Exit(130)


@app.command()
def index_taxonomy(
    config: Path = typer.Option(ENCODER_YAML, help="Index config (`table:` and `encoder:`)."),
    taxonomy: Path = typer.Option(GPC_TXT, help="Raw GPC taxonomy file."),
    db_dir: Path = typer.Option(LANCEDB_DIR, help="LanceDB directory."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Rebuild the table if it already exists."),
):
    """Embed every GPC category (full path, as a passage) into a LanceDB table for this encoder."""
    from .taxonomy_index import build_taxonomy_index, load_index_config

    name, rows = build_taxonomy_index(load_index_config(config), taxonomy, db_dir, overwrite)
    typer.echo(f"{rows:,} categories -> table {name!r} in {db_dir}")


@app.command()
def search_taxonomy(
    titles: list[str] = typer.Argument(..., help="One or more product titles."),
    k: int = typer.Option(5, help="Categories to return per title."),
    config: Path = typer.Option(ENCODER_YAML, help="Encoder config (must match the one used to index)."),
    db_dir: Path = typer.Option(LANCEDB_DIR, help="LanceDB directory."),
):
    """Show the top-k GPC categories for product titles (to sanity-check the index)."""
    from .taxonomy_index import load_index_config, search_categories

    for title, hits in zip(titles, search_categories(titles, load_index_config(config), k, db_dir), strict=True):
        typer.echo(f"\n{title}")
        for h in hits:
            typer.echo(f"  {1 - h['_distance']:.3f}  [{h['id']}] {h['path']}")


@app.command()
def eval_retrieval(
    dataset: str = typer.Option("shopify_test", help="shopify_test or shopify_train."),
    config: Path = typer.Option(ENCODER_YAML, help="Encoder config (`table:` + `encoder:`); its index must be built."),
    k: list[int] = typer.Option([1, 5, 10, 20], help="Cutoffs for recall@k; repeatable. The largest is the search depth."),
    taxonomy: Path = typer.Option(GPC_TXT, help="Raw GPC taxonomy file."),
    db_dir: Path = typer.Option(LANCEDB_DIR, help="LanceDB directory."),
    out_dir: Path = typer.Option(ARTIFACTS_DIR / "eval", help="Results go to <out-dir>/<table>/<dataset>/."),
    limit: int | None = typer.Option(None, help="Score a seeded sample of this many rows (quick check)."),
    seed: int = typer.Option(0, help="Sample seed (with --limit)."),
    translated: bool = typer.Option(False, "--translated", help="Embed the English titles from `translate-run`; results go to <table>-en."),
    translations_dir: Path = typer.Option(TRANSLATE_OUT, help="Translation output directory (with --translated)."),
    text: str = typer.Option("title", help="Product text: title, or title_desc = \"Title: ...\\nDescription: ...\" "
                             "(use a config whose instruction mentions the description; results get -desc)."),
    desc_chars: int = typer.Option(500, help="With --text title_desc: description cut to this many characters."),
):
    """Score title -> GPC retrieval (instruction + title vs the LanceDB index) on a labelled dataset."""
    from .evaluate import evaluate, load_translation_table
    from .taxonomy_index import load_index_config

    translations = load_translation_table(translations_dir) if translated else None
    m = evaluate(dataset, load_index_config(config), k, taxonomy, db_dir, DATA_PROCESSED, out_dir, limit, seed,
                 translations=translations, text=text, desc_chars=desc_chars)

    def line(name: str, agg: dict) -> str:
        keys = [key for key in agg if "@" in key and not key.startswith(("hier_precision", "hier_recall"))]
        return f"  {name:<28} n={agg['n']:<6} " + "  ".join(f"{key}={agg[key]:.3f}" for key in keys)

    typer.echo(f"{m['dataset']} | table {m['table']} | k={m['k']}" + (f" | sample {m['limit']}" if m["limit"] else ""))
    typer.echo(line("overall", m["overall"]))
    rel = m["overall"]["top1_relation"]
    typer.echo("  top-1 vs gold: " + "  ".join(f"{name} {share:.1%}" for name, share in rel.items()))
    if "text" in m:
        typer.echo(f"  text: {m['text']['mode']} (descriptions cut to {m['text']['desc_chars']} chars; "
                   f"{m['text']['rows_with_description']:,} rows have one)")
    if "translated" in m:
        t = m["translated"]
        typer.echo(f"  translated titles: {t['rows_changed']:,} changed, {t['rows_without_translation']:,} without a "
                   f"translation (embedded as is)")
    for title, key in (("by gold levels", "by_gold_levels"), ("seen in Shopify train", "by_seen_in_train"),
                       ("by language (en / xx = nothing to translate / other)", "by_language")):
        if key in m:
            typer.echo(title)
            for group, agg in m[key].items():
                typer.echo(line(group, agg))
    typer.echo(f"-> {m['output_dir']}/metrics.json, predictions.jsonl")


@app.command()
def eval_misses(
    table: str | None = typer.Option(None, help="Result folder under eval-dir, e.g. qwen3-embedding-0.6B-1024D-full-llm-en-v1-en."),
    config: Path | None = typer.Option(None, help="Or an encoder config: its table (plus -en with --translated)."),
    translated: bool = typer.Option(False, "--translated", help="With --config: the --translated run (<table>-en)."),
    dataset: str = typer.Option("shopify_test", help="shopify_test or shopify_train."),
    k: int = typer.Option(20, help="A miss = gold not in the top k (the run must be at least k deep)."),
    examples: int = typer.Option(3, help="Example titles to print per cause (5 are saved)."),
    taxonomy: Path = typer.Option(GPC_TXT, help="Raw GPC taxonomy file."),
    eval_dir: Path = typer.Option(ARTIFACTS_DIR / "eval", help="Where eval-retrieval wrote results."),
    translations_dir: Path = typer.Option(TRANSLATE_OUT, help="Translation output (title languages for the tags)."),
):
    """Sort a saved run's misses at k into causes (near miss, same branch, wrong branch) and tags
    (brand-only title, label cut back, unseen category, ...). No model is loaded."""
    from .misses import CAUSES, NEAR_MISS, analyze_misses
    from .taxonomy_index import load_index_config

    if (table is None) == (config is None):
        raise typer.BadParameter("give --table or --config (not both)")
    if config is not None:
        table = load_index_config(config).table + ("-en" if translated else "")
    r = analyze_misses(table, dataset, k, taxonomy, eval_dir, DATA_PROCESSED, translations_dir, examples=max(examples, 5))
    n, m = r["rows"], r["misses"]
    typer.echo(f"{dataset} | {table} | recall@{k} {r[f'recall@{k}']:.3f} | {m:,} misses of {n:,} rows")
    typer.echo(f"  {'cause':<20}{'misses':>8}{'% misses':>10}{'% rows':>8}{f'recall@{k} if fixed':>22}")
    for c in CAUSES:
        v = r["causes"][c]
        typer.echo(f"  {c:<20}{v['n']:>8,}{v['share_of_misses']:>10.1%}{v['n'] / n:>8.1%}{v[f'recall@{k}_if_fixed']:>22.3f}")
    typer.echo(f"  near misses ({', '.join(NEAR_MISS)}) all fixed -> recall@{k} {r[f'recall@{k}_if_near_misses_fixed']:.3f}")
    typer.echo(f"  {'tag (overlapping)':<22}{'rows':>8}{'misses':>8}{'% misses':>10}{'miss rate with':>16}{'without':>9}")
    for t, v in r["tags"].items():
        w = "-" if v["miss_rate_with"] is None else f"{v['miss_rate_with']:.1%}"
        wo = "-" if v["miss_rate_without"] is None else f"{v['miss_rate_without']:.1%}"
        typer.echo(f"  {t:<22}{v['rows']:>8,}{v['misses']:>8,}{v['share_of_misses']:>10.1%}{w:>16}{wo:>9}")
    typer.echo("  most misses by gold top-level category:")
    for l1, v in list(r["by_gold_l1"].items())[:8]:
        top = max(CAUSES, key=lambda c: v[c])
        typer.echo(f"    {l1[:34]:<35}{v['misses']:>6,}  (mostly {top}: {v[top]:,})")
    for c in CAUSES:
        for e in r["examples"][c][:examples]:
            title = e.get("title_en", e["title"])
            typer.echo(f"  [{c}] {title[:70]!r}\n      gold: {e['gold']}\n      top1: {e['top3'][0] if e['top3'] else '-'}")
    typer.echo(f"-> {r['output']}")


@app.command()
def eval_compare(
    config: list[Path] | None = typer.Option(None, help="Encoder configs to compare (repeatable); the first is the baseline."),
    table: list[str] | None = typer.Option(None, help="Result folders under eval-dir to add after the configs, e.g. reranked runs (repeatable)."),
    dataset: str = typer.Option("shopify_test", help="shopify_test or shopify_train."),
    taxonomy: Path = typer.Option(GPC_TXT, help="Raw GPC taxonomy file."),
    eval_dir: Path = typer.Option(ARTIFACTS_DIR / "eval", help="Where eval-retrieval / eval-rerank wrote results."),
    by_language: bool = typer.Option(False, "--by-language", help="Also acc@1 / MRR per title language (from translate-run)."),
    translations_dir: Path = typer.Option(TRANSLATE_OUT, help="Translation output directory (with --by-language)."),
):
    """Compare saved eval-retrieval / eval-rerank runs side by side, on the rows they all share."""
    from .evaluate import COMPARE_METRICS, RELATIONS, compare
    from .taxonomy_index import load_index_config

    tables = [load_index_config(c).table for c in config or []] + list(table or [])
    if len(tables) < 2:
        raise typer.BadParameter("give at least two runs with --config and/or --table")
    if len(set(tables)) != len(tables):
        raise typer.BadParameter("the same run is listed twice")
    group_of = None
    if by_language:
        from .evaluate import language_group, load_translation_table

        group_of = {t: language_group(lang) for t, (lang, _) in load_translation_table(translations_dir).items()}
    r = compare(tables, dataset, taxonomy, eval_dir, group_of)
    counts = ", ".join(f"{t} {n}" for t, n in r["rows_per_table"].items())
    typer.echo(f"{dataset} | {r['n']} shared rows ({counts}) | k={r['k']}")

    base, *others = tables
    names = [f"[{i}]" for i in range(len(tables))]
    for i, t in enumerate(tables):
        typer.echo(f"  {names[i]} {t}" + ("  (baseline)" if i == 0 else ""))
    keys = [k for k in COMPARE_METRICS if k in r["metrics"][base]] + [k for k in r["metrics"][base] if k.startswith("mrr@") and k not in COMPARE_METRICS]
    header = f"  {'metric':<14}" + "".join(f"{n:>9}" for n in names) + "".join(f"{'Δ' + n:>9}" for n in names[1:])
    typer.echo(header)
    for k in keys:
        vals = [r["metrics"][t][k] for t in tables]
        typer.echo(f"  {k:<14}" + "".join(f"{v:>9.3f}" for v in vals) + "".join(f"{v - vals[0]:>+9.3f}" for v in vals[1:]))
    for name in RELATIONS:
        vals = [r["metrics"][t]["top1_relation"][name] for t in tables]
        typer.echo(f"  {'top1 ' + name:<14}" + "".join(f"{v:>9.1%}" for v in vals) + "".join(f"{v - vals[0]:>+9.1%}" for v in vals[1:]))
    if "groups" in r:
        typer.echo("by title language (en / xx = nothing to translate / other / unknown = not translated)")
        for g in r["groups"][base]:
            n = r["groups"][base][g]["n"]
            for key in ("acc@1", "mrr@10"):
                if key not in r["groups"][base][g]:
                    continue
                vals = [r["groups"][t].get(g, {}).get(key, float("nan")) for t in tables]
                typer.echo(f"  {g + ' ' + key + f' (n={n})':<28}" + "".join(f"{v:>9.3f}" for v in vals)
                           + "".join(f"{v - vals[0]:>+9.3f}" for v in vals[1:]))


@app.command()
def eval_rerank(
    config: Path = typer.Option(ENCODER_YAML, help="Encoder config whose index shortlists the candidates."),
    reranker_config: Path = typer.Option(RERANKER_YAML, "--reranker", help="Reranker config (`reranker:` block)."),
    dataset: str = typer.Option("shopify_test", help="shopify_test or shopify_train."),
    k: int = typer.Option(20, help="Shortlist depth: candidates reranked per title (the recall ceiling)."),
    alpha: list[float] = typer.Option([1.0], help="Final = alpha*rerank + (1-alpha)*cosine; repeatable (reranker runs once)."),
    model: str | None = typer.Option(None, help="Override the reranker model, e.g. Qwen/Qwen3-Reranker-4B."),
    batch_size: int | None = typer.Option(None, help="Override pairs per forward pass."),
    device: str | None = typer.Option(None, help="Override the device (cuda, mps, cpu)."),
    taxonomy: Path = typer.Option(GPC_TXT, help="Raw GPC taxonomy file."),
    db_dir: Path = typer.Option(LANCEDB_DIR, help="LanceDB directory."),
    out_dir: Path = typer.Option(ARTIFACTS_DIR / "eval", help="Reads saved shortlists from and writes results to here."),
    limit: int | None = typer.Option(None, help="Score a seeded sample of this many rows (same rows as eval-retrieval --limit)."),
    seed: int = typer.Option(0, help="Sample seed (with --limit)."),
    translated: bool = typer.Option(False, "--translated", help="English titles: shortlists from the --translated "
                                    "retrieval run (<table>-en), English titles to the reranker."),
    translations_dir: Path = typer.Option(TRANSLATE_OUT, help="Translation output directory (with --translated)."),
    text: str = typer.Option("title", help="Product text: title, or title_desc = \"Title: ...\\nDescription: ...\" "
                             "(use a config whose instruction mentions the description; shortlists from the -desc retrieval run)."),
    desc_chars: int = typer.Option(500, help="With --text title_desc: description cut to this many characters."),
):
    """Embedding top-k -> cross-encoder rerank -> score, next to embedding-only on the same rows."""
    from dataclasses import replace

    from .evaluate import RELATIONS, evaluate_rerank
    from .reranker import RerankerConfig
    from .taxonomy_index import load_index_config

    rcfg = RerankerConfig.from_yaml(reranker_config)
    overrides = {"model": model, "batch_size": batch_size, "device": device}
    rcfg = replace(rcfg, **{key: v for key, v in overrides.items() if v is not None})
    from .evaluate import load_translation_table

    translations = load_translation_table(translations_dir) if translated else None
    results = evaluate_rerank(dataset, load_index_config(config), rcfg, k, alpha, taxonomy, db_dir,
                              DATA_PROCESSED, out_dir, limit, seed, translations=translations, text=text,
                              desc_chars=desc_chars)

    first = results[0]
    typer.echo(f"{dataset} | {first['embedding_table']} top-{k} ({first['shortlist_source']}) -> {rcfg.model}"
               + (f" | sample {limit}" if limit else ""))
    typer.echo(f"  recall ceiling (gold in the top-{k}): {first['recall_ceiling']:.3f}")
    emb = first["embedding_overall"]
    keys = [key for key in emb if "@" in key and not key.startswith(("hier_precision", "hier_recall"))]
    typer.echo(f"  {'':<22}" + "".join(f"{key:>14}" for key in keys))
    typer.echo(f"  {'embedding only':<22}" + "".join(f"{emb[key]:>14.3f}" for key in keys))
    for m in results:
        o = m["overall"]
        typer.echo(f"  {'reranked a=' + format(m['alpha'], 'g'):<22}" + "".join(f"{o[key]:>14.3f}" for key in keys))
    for m in results:
        rel = m["overall"]["top1_relation"]
        typer.echo(f"  top-1 vs gold (a={m['alpha']:g}): " + "  ".join(f"{name} {rel[name]:.1%}" for name in RELATIONS))
        typer.echo(f"  -> {m['output_dir']}/metrics.json, predictions.jsonl")


@app.command()
def eval_blend(
    table: str = typer.Option(..., help="A saved eval-rerank run (its folder name under eval-dir)."),
    dataset: str = typer.Option("shopify_test", help="shopify_test or shopify_train."),
    alpha: list[float] | None = typer.Option(None, help="Blend weights to try (repeatable). Default: 0, 0.1, ..., 1."),
    norm: str = typer.Option("none", help="none, or minmax: rescale both scores to 0-1 per title before blending."),
    save: float | None = typer.Option(None, help="Also write this alpha as its own result folder (for eval-compare)."),
    taxonomy: Path = typer.Option(GPC_TXT, help="Raw GPC taxonomy file."),
    eval_dir: Path = typer.Option(ARTIFACTS_DIR / "eval", help="Where eval-rerank wrote its results."),
):
    """Re-blend a saved eval-rerank run: alpha*rerank + (1-alpha)*cosine, no model needed."""
    from .evaluate import blend, save_blend

    alphas = alpha or [round(i / 10, 1) for i in range(11)]
    r = blend(table, dataset, alphas, norm, taxonomy, eval_dir)
    keys = [key for key in next(iter(r["results"].values())) if "@" in key
            and not key.startswith(("hier_precision", "hier_recall"))]
    typer.echo(f"{dataset} | {r['n']} rows | top-{r['k']} shortlist | norm={norm}"
               "  (alpha 0 = embedding order, 1 = reranker only)")
    typer.echo(f"  {'alpha':<7}" + "".join(f"{key:>14}" for key in keys) + f"{'ancestor':>10}{'descendant':>12}")
    best = max(r["results"], key=lambda a: r["results"][a]["acc@1"])
    for a, m in r["results"].items():
        rel = m["top1_relation"]
        typer.echo(f"  {a:<7g}" + "".join(f"{m[key]:>14.3f}" for key in keys)
                   + f"{rel['ancestor']:>10.1%}{rel['descendant']:>12.1%}" + ("  <- best acc@1" if a == best else ""))
    typer.echo("  (choosing alpha on a test set makes that row optimistic; pick it on validation data)")
    if save is not None:
        m = save_blend(table, dataset, save, norm, taxonomy, DATA_PROCESSED, eval_dir)
        typer.echo(f"-> {m['output_dir']}/metrics.json, predictions.jsonl")


@app.command()
def hf_upload(
    file: list[str] | None = typer.Option(None, help="File name(s) from configs/hf_data.yaml; repeatable. Default: all."),
    repo_id: str | None = typer.Option(None, help="<user>/<repo>; overrides the config."),
    config: Path = typer.Option(HF_DATA_YAML, help="Hugging Face data config."),
    message: str | None = typer.Option(None, help="Commit message."),
    yes: bool = typer.Option(False, "--yes", help="Skip the confirmation prompt."),
):
    """Upload generated datasets (negatives, translations, rerank groups, taxonomy) to a private HF dataset repo."""
    from .hf_data import HFDataConfig, upload
    from .paths import PROJECT_ROOT

    cfg = HFDataConfig.from_yaml(config)
    repo = cfg.resolve_repo(repo_id)
    chosen = cfg.select(file)
    for f in chosen:
        path = PROJECT_ROOT / f.local
        size = f"{path.stat().st_size / 1e6:.1f} MB" if path.is_file() else "missing, skipped"
        typer.echo(f"  {f.name:<16} {f.local} -> {f.remote} ({size})")
    if not yes:
        typer.confirm(f"Upload to {'private' if cfg.private else 'PUBLIC'} dataset repo {repo}?", abort=True)
    result = upload(cfg, file, repo_id, message=message)
    typer.echo(f"uploaded {', '.join(result['uploaded'])} -> https://huggingface.co/datasets/{repo}")
    if result["missing"]:
        typer.echo(f"skipped (not found locally): {', '.join(result['missing'])}")


@app.command()
def hf_download(
    file: list[str] | None = typer.Option(None, help="File name(s) from configs/hf_data.yaml; repeatable. Default: all."),
    repo_id: str | None = typer.Option(None, help="<user>/<repo>; overrides the config."),
    config: Path = typer.Option(HF_DATA_YAML, help="Hugging Face data config."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace files that already exist locally."),
):
    """Download generated datasets from the HF dataset repo to their local paths (e.g. on a training pod)."""
    from .hf_data import HFDataConfig, download

    result = download(HFDataConfig.from_yaml(config), file, repo_id, overwrite=overwrite)
    typer.echo(f"{result['repo']}: downloaded {result['downloaded'] or 'nothing'}")
    if result["skipped"]:
        typer.echo(f"already present (use --overwrite to replace): {', '.join(result['skipped'])}")


@app.command()
def translate_preview(
    config: Path = typer.Option(TRANSLATE_YAML, help="Translation config."),
    dataset: list[str] | None = typer.Option(None, help="Only titles from these sets (repeatable); overrides `datasets:` in the config."),
    out_dir: Path = typer.Option(TRANSLATE_OUT, help="Translation output directory."),
    limit: int | None = typer.Option(None, help="Preview a seeded sample of this many titles."),
    seed: int = typer.Option(0, help="Sample seed (with --limit)."),
    write_sample: Path | None = typer.Option(
        ARTIFACTS_DIR / "translate_sample_request.txt", help="Write the first call's full request here."
    ),
):
    """Show what `translate-run` would send (titles, dynamic batches), without calling the API."""
    import json

    from .translate import TranslateConfig, load_titles, pack_rows
    from .translate.generate import SYSTEM_PROMPT, select_rows, user_message_for

    cfg = TranslateConfig.from_yaml(config)
    if dataset:
        from dataclasses import replace

        cfg = replace(cfg, datasets=tuple(dataset))
    total = load_titles(cfg.datasets, DATA_PROCESSED)
    rows = select_rows(cfg.datasets, out_dir, DATA_PROCESSED, limit, seed)
    groups = pack_rows(rows, cfg.max_rows_per_request, cfg.max_chars_per_request)
    sizes = sorted(len(g) for g in groups)
    chars = sum(len(r["title"]) for r in rows)
    typer.echo(f"model={cfg.model} reasoning_effort={cfg.reasoning_effort} datasets={list(cfg.datasets)}")
    typer.echo(f"{total.height:,} distinct titles ({int(total['n'].sum()):,} rows); {len(rows):,} to translate, "
               f"{chars:,} chars (~{chars // 4:,} tokens of titles, rough)")
    if groups:
        typer.echo(f"-> {len(groups):,} calls, {cfg.concurrency} at a time; titles per call: min {sizes[0]}, "
                   f"median {sizes[len(sizes) // 2]}, max {sizes[-1]} (cap {cfg.max_rows_per_request} titles / "
                   f"{cfg.max_chars_per_request:,} chars)")
        typer.echo(f"system prompt: {len(SYSTEM_PROMPT):,} chars (~{len(SYSTEM_PROMPT) // 4:,} tokens, rough)")
        user = user_message_for(groups[0])
        typer.echo("\nfirst user message (first 10 lines):\n" + "\n".join(user.splitlines()[:10]))
        if write_sample:
            # client=object() so no OpenAI client (or API key) is needed to build the request.
            kwargs = cfg.make_client(client=object()).request_kwargs(SYSTEM_PROMPT, user)
            write_sample.parent.mkdir(parents=True, exist_ok=True)
            write_sample.write_text(json.dumps(kwargs, indent=1, ensure_ascii=False), encoding="utf-8")
            typer.echo(f"\nwrote first request -> {write_sample}")


@app.command()
def translate_run(
    config: Path = typer.Option(TRANSLATE_YAML, help="Translation config."),
    dataset: list[str] | None = typer.Option(None, help="Only titles from these sets (repeatable); overrides `datasets:` in the config."),
    out_dir: Path = typer.Option(TRANSLATE_OUT, help="Translation output directory."),
    limit: int | None = typer.Option(None, help="Only translate a seeded sample of this many titles (pilot runs)."),
    seed: int = typer.Option(0, help="Sample seed (with --limit)."),
    yes: bool = typer.Option(False, "--yes", help="Skip the confirmation prompt."),
):
    """Translate titles into English via the OpenAI API (billed). Re-run to resume or retry failures."""
    import json

    from .translate import TranslateConfig, export_csv, language_stats, pack_rows, run
    from .translate.generate import select_rows

    cfg = TranslateConfig.from_yaml(config)
    if dataset:
        from dataclasses import replace

        cfg = replace(cfg, datasets=tuple(dataset))
    rows = select_rows(cfg.datasets, out_dir, DATA_PROCESSED, limit, seed)
    if not rows:
        typer.echo(f"nothing to do; CSV -> {export_csv(out_dir)}")
        return
    n_calls = len(pack_rows(rows, cfg.max_rows_per_request, cfg.max_chars_per_request))
    if not yes:
        typer.confirm(f"Translate {len(rows):,} titles in ~{n_calls:,} calls to {cfg.model}?", abort=True)

    def progress(c: dict) -> None:
        if c["calls_done"] % 10 == 0 or not c["calls_queued"]:
            typer.echo(f"{c['calls_done']:,} calls done, {c['calls_queued']:,} queued | "
                       f"{c['rows_written']:,}/{c['rows_to_do']:,} titles")

    report = run(cfg, out_dir, DATA_PROCESSED, limit, seed, on_progress=progress)
    for key in ("summary", "usage", "issues", "languages"):
        typer.echo(f"{key}: {json.dumps(report[key], sort_keys=key != 'languages')}")
    typer.echo(f"CSV -> {export_csv(out_dir)}")
    stats = language_stats(out_dir)
    total = sum(stats.values()) or 1
    typer.echo("all translated titles by language: " + ", ".join(f"{k} {v / total:.1%}" for k, v in list(stats.items())[:10]))
    if report["summary"].get("interrupted"):
        typer.echo("interrupted: queued calls cancelled, in-flight results saved. Re-run to continue.")
        raise typer.Exit(130)


@app.command()
def translate_negatives(
    split: list[str] = typer.Option(["train", "test"], help="Negatives splits to convert (repeatable)."),
    negatives_dir: Path = typer.Option(NEGATIVES_OUT, help="Where {split}_negatives.jsonl live; output goes here too."),
    translations_dir: Path = typer.Option(TRANSLATE_OUT, help="Translation output directory (from `translate-run`)."),
):
    """Add English titles to the hard negatives: {split}_negatives.jsonl -> {split}_negatives_en.jsonl
    (same rows plus `title_en` and `lang`), for fine-tuning on English titles. No API calls."""
    from .evaluate import load_levels_dropped
    from .translate import translate_negatives as run_join

    any_missing = False
    for sp in split:
        src = negatives_dir / f"{sp}_negatives.jsonl"
        if not src.exists():
            raise typer.BadParameter(f"{src} not found; run `rbc negatives-run --split {sp}` first")
        dst = negatives_dir / f"{sp}_negatives_en.jsonl"
        c = run_join(src, dst, translations_dir, load_levels_dropped(f"shopify_{sp}", DATA_PROCESSED))
        typer.echo(f"{sp}: {c['rows']:,} rows | {c.get('translated', 0):,} translated | "
                   f"{c.get('kept', 0):,} already English or nothing to translate | {c.get('missing', 0):,} without "
                   f"a translation (original title kept) | label cut-back known for {c.get('levels_dropped_known', 0):,} -> {dst}")
        any_missing |= bool(c.get("missing"))
        for t in c["missing_examples"]:
            typer.echo(f"    missing: {t[:100]!r}")
    if any_missing:
        typer.echo("To fill the gaps: `rbc translate-run` (resumable), then run this command again.")



@app.command()
def rerank_data(
    miner: list[Path] = typer.Option(
        [CONFIGS_DIR / "encoder_full_en_masking_v1.yaml", ENCODER_YAML],
        help="Encoder configs whose top-k supplies the retriever negatives (index must be built); repeatable. "
             "Default: the masked full model + the base model (the fine-tuned one saw these titles).",
    ),
    negatives: Path = typer.Option(NEGATIVES_OUT / "train_negatives_en.jsonl", help="Contrastive dataset with English titles."),
    out_dir: Path = typer.Option(DATA_PROCESSED / "rerank", help="Writes train_groups.jsonl, val_groups.jsonl, summary.json."),
    n_retriever: int = typer.Option(9, help="Negatives from the miners' top-k (interleaved)."),
    n_ancestor: int = typer.Option(2, help="Gold's parent, grandparent, ... (exact labels only)."),
    n_llm: int = typer.Option(3, help="LLM negatives, one per type (s/c/x) first."),
    n_easy: int = typer.Option(1, help="Random categories from the gold's L1."),
    depth: int = typer.Option(30, help="Miner candidates considered per title."),
    skip_top: int = typer.Option(0, help="Skip each miner's first N non-gold candidates (mine deeper)."),
    val_frac: float = typer.Option(0.05, help="Share of titles in val_groups.jsonl (split by English title)."),
    keep_brand_only: bool = typer.Option(False, "--keep-brand-only", help="Keep titles with nothing to translate (lang xx)."),
    seed: int = typer.Option(0, help="Seed for the split and the easy negatives."),
    limit: int | None = typer.Option(None, help="Use only the first N usable rows (quick check)."),
    taxonomy: Path = typer.Option(GPC_TXT, help="Raw GPC taxonomy file."),
    db_dir: Path = typer.Option(LANCEDB_DIR, help="LanceDB directory."),
):
    """Reranker fine-tuning data: one group per train title (gold + mined, ancestor, LLM and easy negatives),
    built from the embedder's contrastive dataset with English titles. No model is trained."""
    from .rerank_data import GroupSpec, build_rerank_data
    from .taxonomy_index import load_index_config

    spec = GroupSpec(n_retriever=n_retriever, n_ancestor=n_ancestor, n_llm=n_llm, n_easy=n_easy, depth=depth,
                     skip_top=skip_top, val_frac=val_frac, keep_brand_only=keep_brand_only, seed=seed)
    s = build_rerank_data([load_index_config(m) for m in miner], negatives, out_dir, spec, taxonomy, db_dir,
                          DATA_PROCESSED, limit=limit)
    typer.echo(f"{s['rows_used']:,} titles used | dropped {s['dropped']} | groups {s['groups']} | "
               f"exact labels {s['exact_labels']:,}")
    typer.echo(f"negatives per group {s['negatives_per_group']} | sources {s['negative_sources']}")
    typer.echo("gold rank by miner (train titles vs test titles; a big gap = the miner memorised train):")
    for m, v in s["gold_rank_by_miner"].items():
        tr, te = v["train_titles"], v["test_titles"]
        test = f"acc@1 {te['acc@1']:.3f}  R@20 {te['recall@20']:.3f}" if te else "no saved test run"
        typer.echo(f"  {m}\n    train acc@1 {tr['acc@1']:.3f}  R@20 {tr['recall@20']:.3f} | test {test}")
    typer.echo(f"-> {s['outputs']['train']}, {s['outputs']['val']}, summary.json")


@app.command()
def audit_labels(
    out: Path = typer.Option(DATA_PROCESSED / "shopify_gpc_flagged.csv", help="CSV with train + test rows and the flags."),
    config: Path = typer.Option(ENCODER_YAML, help="Encoder that judges the labels: the *base* model (never saw them)."),
    min_rank: int = typer.Option(200, help="Suspect if the base model ranks the gold below this (of all categories)..."),
    top_l1: int = typer.Option(20, help="...and none of its top-N categories is in the gold's L1 branch."),
    taxonomy: Path = typer.Option(GPC_TXT, help="Raw GPC taxonomy file."),
    db_dir: Path = typer.Option(LANCEDB_DIR, help="LanceDB directory (the base model's category table)."),
    translations_dir: Path = typer.Option(TRANSLATE_OUT, help="Translation output directory (English titles)."),
):
    """Flag Shopify rows whose category looks wrong (an independent base model disagrees), too broad
    (top-level gold) or can't be judged (brand/model code only). Writes a CSV; labels are not changed."""
    from .evaluate import load_translation_table
    from .label_audit import AuditSpec
    from .label_audit import audit_labels as run_audit
    from .taxonomy_index import load_index_config

    df = run_audit(load_index_config(config), load_translation_table(translations_dir), taxonomy,
                   AuditSpec(min_rank=min_rank, top_l1=top_l1), DATA_PROCESSED, db_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(out)
    for split in ("train", "test"):
        d = df.filter(pl.col("split") == split)
        n = d.height
        typer.echo(f"{split:<6}{n:>7,} rows | suspect label {d['flag_suspect_label'].sum():>5,} "
                   f"({d['flag_suspect_label'].mean():.1%}) | too broad {d['flag_too_broad'].sum():>5,} "
                   f"({d['flag_too_broad'].mean():.1%}) | uninformative title {d['flag_uninformative_title'].sum():>5,} "
                   f"({d['flag_uninformative_title'].mean():.1%})")
    typer.echo(f"-> {out}")


if __name__ == "__main__":
    app()
