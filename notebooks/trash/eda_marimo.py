import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Import Dependencies
    """)
    return


@app.cell
def _():
    import marimo as mo
    import polars as pl
    from retrieval_based_classification.paths import DATA_PROCESSED

    return DATA_PROCESSED, mo, pl


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load Datasets
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Load GPC Labeled Shopify Datasets
    """)
    return


@app.cell
def _(DATA_PROCESSED, pl):
    shopify_train = pl.read_csv(DATA_PROCESSED / "shopify_train_gpc.csv")
    shopify_test = pl.read_csv(DATA_PROCESSED / "shopify_test_gpc.csv")
    return shopify_test, shopify_train


@app.cell
def _(pl, shopify_test, shopify_train):
    def pairs(df, title_col):
        return (df.filter(pl.col("gpc_id").is_not_null() & (pl.col(title_col).str.strip_chars() != ""))
                  .select(title=title_col, gpc_id="gpc_id", gpc_path="gpc_path"))

    train_pairs = pairs(shopify_train, "product_title")
    test_pairs = pairs(shopify_test, "product_title")
    return test_pairs, train_pairs


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Analyze Distribution of Google Product Categories in Data
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Join with Google Product Categories
    """)
    return


@app.cell
def _(pl, test_pairs, train_pairs):
    all_pairs = pl.concat([
        train_pairs.with_columns(dataset=pl.lit("shopify_train")),
        test_pairs.with_columns(dataset=pl.lit("shopify_test")),
    ]).with_columns(
        level1=pl.col("gpc_path").str.split(" > ").list.get(0),
        level2=pl.col("gpc_path").str.split(" > ").list.slice(0, 2).list.join(" > "),
        depth=pl.col("gpc_path").str.split(" > ").list.len(),
    )
    return (all_pairs,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Per-Category Counts Within Data
    """)
    return


@app.cell
def _(all_pairs, pl):
    gpc_dist = (
        all_pairs.group_by("dataset", "gpc_id", "gpc_path").len("count")
        .with_columns(share=pl.col("count") / pl.col("count").sum().over("dataset"))
        .sort("dataset", "count", descending=[False, True])
    )

    gpc_dist
    return (gpc_dist,)


@app.cell
def _(gpc_dist, pl):
    gpc_summary = (
        gpc_dist.group_by("dataset").agg(
            rows=pl.col("count").sum(),
            unique_gpcs=pl.len(),
            top10_share=pl.col("share").sort(descending=True).head(10).sum(),
            median_per_gpc=pl.col("count").median(),
            gpcs_with_1_row=(pl.col("count") == 1).sum(),
            gpcs_under_5_rows=(pl.col("count") < 5).sum(),
        ).sort("dataset")
    )

    gpc_summary
    return


@app.cell
def _(all_pairs, pl, train_pairs):
    _train_ids = train_pairs["gpc_id"].unique()
    seen_in_train = (
        all_pairs.filter(pl.col("dataset") != "shopify_train")
        .group_by("dataset").agg(
            row_share_seen=pl.col("gpc_id").is_in(_train_ids).mean(),
            unique_gpcs=pl.col("gpc_id").n_unique(),
            unique_gpcs_seen=pl.col("gpc_id").filter(pl.col("gpc_id").is_in(_train_ids)).n_unique(),
        )
    )

    seen_in_train
    return


if __name__ == "__main__":
    app.run()
