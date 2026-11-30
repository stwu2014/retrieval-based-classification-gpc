"""CLI commands removed from cli.py with the L1 routing and parent-level experiments
(index-router, eval-route, eval-router, eval-parents). Reference only: not importable as is
(they used `app` and the modules now in src/trash/)."""

@app.command()
def index_router(
    config: Path = typer.Option(ENCODER_YAML, help="Encoder config; its category table must exist (`rbc index-taxonomy`)."),
    taxonomy: Path = typer.Option(GPC_TXT, help="Raw GPC taxonomy file."),
    db_dir: Path = typer.Option(LANCEDB_DIR, help="LanceDB directory."),
    translated: bool = typer.Option(False, "--translated", help="Embed the English train titles (table <table>-en-train-titles)."),
    translations_dir: Path = typer.Option(TRANSLATE_OUT, help="Translation output directory (with --translated)."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Rebuild the router table if it exists."),
):
    """Set up two-stage retrieval: add an l1 column to the category table (in place, no re-embedding) and
    write the kNN router table of Shopify-train title vectors. Then: eval-route --routing two-stage."""
    from .evaluate import load_translation_table
    from .taxonomy_index import load_index_config
    from .twostage import build_router_table

    index = load_index_config(config)
    translations = load_translation_table(translations_dir) if translated else None
    r = build_router_table(index, translations, taxonomy, db_dir, DATA_PROCESSED, overwrite=overwrite)
    typer.echo(f"category table {r['category_table']!r}: l1 column " + ("added" if r["l1_column_added"] else "already there"))
    typer.echo(f"router table {r['router_table']!r}: {r['rows']:,} train titles ({r['unique_titles']:,} unique) in {db_dir}")
    typer.echo(f"next: uv run rbc eval-route --config {config} --routing two-stage" + (" --translated" if translated else ""))


@app.command()
def eval_route(
    dataset: str = typer.Option("shopify_test", help="shopify_test or shopify_train."),
    config: Path = typer.Option(ENCODER_YAML, help="Encoder config (`table:` + `encoder:`); its index must be built."),
    routing: str = typer.Option("oracle", help="oracle = only each title's gold L1; router = L1 probabilities from eval-router "
                                "(in memory); two-stage = kNN router table + filtered LanceDB search (needs `rbc index-router`)."),
    router: list[str] = typer.Option([], help="With --routing router: eval-router run(s), e.g. knn20-t0.05 or leaf-t0.05; repeatable (averaged)."),
    lam: list[float] = typer.Option([], help="Soft routing: score = cos + lam * log p(L1); repeatable (one run each)."),
    top_m: list[int] = typer.Option([], help="Hard routing: the router's top m L1s first (two-stage: at most m L1s searched, default 3); repeatable (one run each)."),
    fill: str = typer.Option("split", help="two-stage: split = slots shared by router probability; merge = rank all hits by cos + lam*log p."),
    min_prob: float = typer.Option(0.05, help="two-stage: search an extra L1 only if its router probability is at least this."),
    min_slots: int = typer.Option(2, help="two-stage split: slots each searched L1 gets at least."),
    flat_below: float = typer.Option(0.0, help="two-stage: flat search when the top L1's probability is below this (0 = never)."),
    neighbors: int = typer.Option(20, help="two-stage: train titles that vote."),
    temperature: float = typer.Option(0.05, help="two-stage: softmax temperature of the vote."),
    k: list[int] = typer.Option([1, 5, 10, 20], help="Cutoffs for recall@k; repeatable. The largest is the search depth."),
    taxonomy: Path = typer.Option(GPC_TXT, help="Raw GPC taxonomy file."),
    db_dir: Path = typer.Option(LANCEDB_DIR, help="LanceDB directory."),
    out_dir: Path = typer.Option(ARTIFACTS_DIR / "eval", help="Results go to <out-dir>/<table>[-en]-route-<...>/<dataset>/."),
    limit: int | None = typer.Option(None, help="Score a seeded sample of this many rows (quick check)."),
    seed: int = typer.Option(0, help="Sample seed (with --limit)."),
    translated: bool = typer.Option(False, "--translated", help="Embed the English titles from `translate-run`."),
    translations_dir: Path = typer.Option(TRANSLATE_OUT, help="Translation output directory (with --translated)."),
):
    """Two-stage retrieval: steer leaf search toward routed L1 branches, scored like eval-retrieval.
    Oracle (gold L1, the upper bound), a saved router from eval-router (soft --lam / hard --top-m, in memory),
    or the real two-stage index (kNN router table, then LanceDB search filtered to the picked L1s)."""
    from .evaluate import evaluate, load_translation_table
    from .parents import _LazyEncoder
    from .router import load_router_probs
    from .routing import ROUTINGS, oracle_search, router_search
    from .taxonomy_index import load_index_config

    if routing not in ROUTINGS:
        raise typer.BadParameter(f"routing must be one of {ROUTINGS}")
    index = load_index_config(config)
    tag = "-en" if translated else ""
    flat = index.table + tag
    translations = load_translation_table(translations_dir) if translated else None
    encoder = _LazyEncoder(index.encoder)

    runs = []  # (table suffix, search, routing info)
    if routing == "two-stage":
        from .twostage import TwoStagePolicy, two_stage_search

        if router:
            raise typer.BadParameter("two-stage uses its own kNN router table; drop --router")
        if len(lam) > 1:
            raise typer.BadParameter("two-stage takes one --lam (for --fill merge)")
        for m_ in top_m or [3]:
            policy = TwoStagePolicy(top_m=m_, min_prob=min_prob, min_slots=min_slots, flat_below=flat_below, fill=fill,
                                    lam=lam[0] if lam else 0.0, neighbors=neighbors, temperature=temperature)
            search = two_stage_search(index, policy, translated, taxonomy, db_dir, encoder)
            runs.append((f"-route-{policy.name}", search, {"method": "two-stage", "level": 1, "index_table": index.table}))
    elif routing == "oracle":
        if router or lam or top_m:
            raise typer.BadParameter("--router / --lam / --top-m are for --routing router")
        runs.append(("-route-oracle-L1", oracle_search(index, db_dir, encoder, cache_tag=tag),
                     {"method": "oracle", "level": 1, "index_table": index.table}))
    else:
        if not router or not (lam or top_m):  # routing == "router"
            raise typer.BadParameter("--routing router needs --router and at least one --lam or --top-m")
        names = [r.removeprefix(f"{flat}-router-").removeprefix("router-") for r in router]
        probs = [load_router_probs(f"{flat}-router-{n}", dataset, out_dir) for n in names]
        src = "+".join(names)
        base = {"method": "router", "level": 1, "index_table": index.table, "routers": names}
        for v in lam:
            runs.append((f"-route-{src}-soft{v:g}", router_search(index, probs, lam=v, db_dir=db_dir, encoder=encoder, cache_tag=tag),
                         base | {"mode": "soft", "lam": v}))
        for m_ in top_m:
            runs.append((f"-route-{src}-top{m_}", router_search(index, probs, top_m=m_, db_dir=db_dir, encoder=encoder, cache_tag=tag),
                         base | {"mode": "hard", "top_m": m_}))

    cols = ["acc@1", "recall@5", "recall@10", "recall@20", "mrr@10", "level1_acc@1"]
    lines, tables = [], []
    for suffix, search, info in runs:
        m = evaluate(dataset, index, k, taxonomy, db_dir, DATA_PROCESSED, out_dir, limit, seed,
                     translations=translations, search=search, table_suffix=suffix, extra={"routing": info})
        tables.append(m["table"])
        lines.append((suffix.removeprefix("-route-"), m["overall"]))
        typer.echo(f"-> {m['output_dir']}")
        stats = getattr(search, "stats", None)
        if stats:  # two-stage diagnostics, added to metrics.json
            path = Path(m["output_dir"]) / "metrics.json"
            saved = json.loads(path.read_text(encoding="utf-8"))
            saved["two_stage"] = stats
            path.write_text(json.dumps(saved, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            ms = stats["ms_per_title"]
            typer.echo(f"   router acc@1 {stats['router_acc@1']:.3f} | gold L1 searched {stats['gold_l1_searched']:.3f} | "
                       f"L1s searched {stats['mean_l1s_searched']:.2f} avg {stats['l1s_searched']} | "
                       f"flat fallback {stats['fallback_flat']} | padded {stats['padded_rows']} | "
                       f"ms/title router {ms['router']:.2f} + leaf {ms['leaf_search']:.2f} + fill {ms['fill']:.2f}")
    flat_metrics = out_dir / flat / dataset / "metrics.json"
    if flat_metrics.exists() and limit is None:
        fm = json.loads(flat_metrics.read_text(encoding="utf-8"))
        if fm.get("limit") is None:
            lines.insert(0, ("(flat, saved run)", fm["overall"]))
    typer.echo(f"{dataset} | {flat} | k={max(k)}" + (f" | sample {limit}" if limit else ""))
    typer.echo(f"  {'routing':<34}" + "".join(f"{c:>13}" for c in cols))
    for name, o in lines:
        typer.echo(f"  {name:<34}" + "".join(f"{o.get(c, float('nan')):>13.3f}" for c in cols))
    typer.echo("compare: uv run rbc eval-compare --dataset " + dataset + f" --table {flat}" + "".join(f" --table {t}" for t in tables))


@app.command()
def eval_router(
    dataset: str = typer.Option("shopify_test", help="shopify_test (knn/probe are fit on shopify_train)."),
    config: Path = typer.Option(ENCODER_YAML, help="Encoder config; its query vectors feed every router."),
    router: list[str] = typer.Option(["leaf", "knn", "probe"], help="leaf (baseline, from the leaf ranking), knn, probe; repeatable."),
    neighbors: int = typer.Option(20, help="knn: train titles that vote."),
    temperature: float = typer.Option(0.05, help="knn / leaf: softmax temperature over cosines."),
    c: float | None = typer.Option(None, "--C", help="probe: inverse regularisation; default picks from 1/10/100 on held-out train."),
    taxonomy: Path = typer.Option(GPC_TXT, help="Raw GPC taxonomy file."),
    db_dir: Path = typer.Option(LANCEDB_DIR, help="LanceDB directory (leaf router)."),
    out_dir: Path = typer.Option(ARTIFACTS_DIR / "eval", help="Results go to <out-dir>/<table>[-en]-router-<name>/<dataset>/."),
    limit: int | None = typer.Option(None, help="Score a seeded sample of this many test rows (quick check)."),
    train_limit: int | None = typer.Option(None, help="Fit knn/probe on a seeded sample of this many train rows (quick check)."),
    seed: int = typer.Option(0, help="Sample seed."),
    translated: bool = typer.Option(False, "--translated", help="Embed English titles (test and train) from `translate-run`."),
    translations_dir: Path = typer.Option(TRANSLATE_OUT, help="Translation output directory (with --translated)."),
):
    """Phase 1 of L1 routing: how often each router puts the gold top-level category first / in its
    top 2-3, with calibration. Saves per-title L1 probabilities for soft routing."""
    from .evaluate import load_translation_table
    from .parents import _LazyEncoder
    from .router import ROUTERS, RouterSpec, evaluate_router
    from .taxonomy_index import load_index_config

    bad = [r for r in router if r not in ROUTERS]
    if bad:
        raise typer.BadParameter(f"router must be one of {ROUTERS}, got {bad}")
    index = load_index_config(config)
    translations = load_translation_table(translations_dir) if translated else None
    encoder = _LazyEncoder(index.encoder)  # one model load shared by all routers
    rows = []
    for r in dict.fromkeys(router):
        spec = RouterSpec(method=r, neighbors=neighbors, temperature=temperature, C=c, seed=seed)
        m = evaluate_router(dataset, index, spec, taxonomy, db_dir, DATA_PROCESSED, out_dir, limit, seed,
                            translations, encoder, train_limit=train_limit)
        rows.append(m)
        typer.echo(f"-> {m['output_dir']}")
    o0 = rows[0]["overall"]
    typer.echo(f"{dataset} | {index.table}{'-en' if translated else ''} | n={o0['n']}" + (f" | sample {limit}" if limit else ""))
    cols = ["acc@1", "acc@2", "acc@3", "acc@5", "mrr", "nll", "ece", "mean_confidence"]
    typer.echo(f"  {'router':<26}" + "".join(f"{x.replace('mean_confidence', 'conf'):>10}" for x in cols) + f"{'acc@1 new/seen title':>24}")
    for m in rows:
        o, by = m["overall"], m.get("by_title_in_train")
        split = f"{by['no'].get('acc@1', float('nan')):.3f}/{by['yes'].get('acc@1', float('nan')):.3f}" if by else "-"
        name = m["table"].split("-router-")[-1] + (f" C={m['router']['C']:g}" if m["router"]["C"] else "")
        typer.echo(f"  {name:<26}" + "".join(f"{o.get(x, float('nan')):>10.3f}" for x in cols) + f"{split:>24}")
    worst = sorted(o0["per_l1"].items(), key=lambda kv: kv[1]["acc@1"])[:5]
    typer.echo(f"  weakest L1s for {rows[0]['router']['method']}: " + ", ".join(f"{k} {v['acc@1']:.2f} (n={v['n']})" for k, v in worst))


@app.command()
def eval_parents(
    config: Path = typer.Option(ENCODER_YAML, help="Encoder config whose taxonomy index scores the parents."),
    dataset: str = typer.Option("shopify_test", help="shopify_test or shopify_train."),
    level: int = typer.Option(1, help="Parent level: 1 = top-level categories (20 used in Shopify train), 2, ..."),
    method: str = typer.Option(
        "max",
        help="max (best match in the subtree), text (the parent's own path), topm (mean of m best), "
        "enriched (the parent's path + its children's names, embedded on the fly; no index needed).",
    ),
    m: int = typer.Option(5, help="Matches averaged per parent with --method topm."),
    top_parents: int | None = typer.Option(None, help="Only the N parents most frequent in Shopify train; others count as misses."),
    l1_instruction: bool = typer.Option(
        False, "--l1-instruction", help="Embed titles with the top-level instruction (parents.L1_QUERY_PREFIX)."
    ),
    query_prefix: str | None = typer.Option(
        None, help="Embed titles with this instruction instead of the config's (use $'...\\n...' for the newline)."
    ),
    translated: bool = typer.Option(False, "--translated", help="Embed the English titles from `translate-run`."),
    translations_dir: Path = typer.Option(TRANSLATE_OUT, help="Translation output directory (with --translated)."),
    taxonomy: Path = typer.Option(GPC_TXT, help="Raw GPC taxonomy file."),
    db_dir: Path = typer.Option(LANCEDB_DIR, help="LanceDB directory."),
    out_dir: Path = typer.Option(ARTIFACTS_DIR / "eval", help="Results go to <out-dir>/<table>-parents-.../<dataset>/."),
    limit: int | None = typer.Option(None, help="Score a seeded sample of this many rows."),
    seed: int = typer.Option(0, help="Sample seed (with --limit)."),
    show: int = typer.Option(20, help="Parents to list in the per-parent table."),
):
    """Predict each title's parent category (default: top-level branch) and score it on its own."""
    from .evaluate import load_translation_table
    from .parents import L1_QUERY_PREFIX, ParentTask, evaluate_parents
    from .taxonomy_index import load_index_config

    if l1_instruction and query_prefix is not None:
        raise typer.BadParameter("give --l1-instruction or --query-prefix, not both")
    prefix = L1_QUERY_PREFIX if l1_instruction else query_prefix
    task = ParentTask(level=level, method=method, m=m, top_parents=top_parents, query_prefix=prefix)
    translations = load_translation_table(translations_dir) if translated else None
    r = evaluate_parents(dataset, load_index_config(config), task, taxonomy, db_dir, DATA_PROCESSED, out_dir,
                         limit=limit, seed=seed, translations=translations)
    t = r["task"]
    typer.echo(f"{dataset} | {r['index_table']} | level {t['level']} parents ({t['candidates']} candidates of "
               f"{t['parents_at_level']}) | method {task.name.split('-', 2)[2]}" + (f" | sample {limit}" if limit else ""))
    if prefix is not None:
        typer.echo(f"  query instruction: {prefix!r}")
    typer.echo(f"  rows {r['rows']:,} | shallower than level {r['shallower']:,} | out of scope {r['out_of_scope']:,}")
    keys = ["acc@1", "acc@3", "acc@5", "mrr", "macro_f1"]

    def line(name, agg):
        return f"  {name:<20} n={agg['n']:<6}" + "".join(f"  {k}={agg[k]:.3f}" for k in keys if k in agg)

    typer.echo(line("overall", r["overall"]))
    if r["out_of_scope"]:
        typer.echo(line("in scope", r["in_scope"]))
    for g, agg in r.get("by_language", {}).items():
        typer.echo(line(f"lang {g}", agg))
    typer.echo(f"  {'parent':<36}{'n':>7}{'pred':>7}{'prec':>7}{'rec':>7}{'f1':>7}")
    for name, v in list(r["overall"]["per_parent"].items())[:show]:
        typer.echo(f"  {name[:35]:<36}{v['n']:>7}{v['predicted']:>7}{v['precision']:>7.3f}{v['recall']:>7.3f}{v['f1']:>7.3f}")
    typer.echo("  most common confusions (gold -> predicted):")
    for c in r["overall"]["top_confusions"][:8]:
        typer.echo(f"    {c['n']:>5}  {c['gold']} -> {c['pred']}")
    typer.echo(f"-> {r['output_dir']}/metrics.json, predictions.jsonl")

