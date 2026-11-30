# Retrieval-Based Classification

CS5787 final project on retrieval-based product classification. A product title is
classified by embedding it and retrieving the closest category from the
[Google Product Taxonomy](#google-product-taxonomy) (GPC, 5,595 categories), stored as
vectors in LanceDB. The embedding model is Qwen3-Embedding-0.6B, used as-is (base) and
fine-tuned contrastively on Shopify products with LLM-generated hard negatives.
Evaluation is on the Shopify test split.

## Pipeline

```
google_product_taxonomy.txt ──► format-taxonomy ──► taxonomy_tree.txt (sent in LLM prompts)
             │
             └──► index-taxonomy ──► LanceDB table (one vector per category)
                                          │
Shopify ──► download-shopify ──► map-shopify-gpc ──► negatives-run ──► hard negatives (fine-tuning)
                                          │
                                          └──► eval-retrieval (Shopify test)
```

| Step | How | Output |
|---|---|---|
| Taxonomy tree | `taxonomy.format_tree` (also `llm_negatives.ipynb` §1) | `data/processed/taxonomy_tree.txt` |
| L1 + L2 summary | `taxonomy.format_l1_summary` | `data/processed/taxonomy_l1_l2.txt` |
| Shopify data | `data.shopify.download_shopify`, `label_shopify` | `data/raw/shopify_*.csv`, `data/processed/shopify_*_gpc.csv` |
| Hard negatives (OpenAI, billed) | `notebooks/llm_negatives.ipynb` | `data/processed/negatives/` |
| Taxonomy index | `index.EmbeddingIndex`, `build_taxonomy_index`, `search_categories` | `artifacts/lancedb/` |
| Evaluation | `evaluation.retrieval` / `reranking` (`notebooks/eval_thin.ipynb`) | `artifacts/eval/<table>/<dataset>/` |

There is no command-line tool any more: everything is a Python call or a notebook. The retired
`rbc` CLI is in `src/trash/cli.py`; its commands map onto the calls shown in each section below.
Secrets (`HF_TOKEN`, `OPENAI_API_KEY`) come from environment variables; a git-ignored `.env` in the
project root is loaded into the environment when the package is imported (variables already set win).

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync                    # create .venv and install dependencies
uv run jupyter lab         # the notebooks; `uv run python` for scripts (no need to activate the venv)
```

The OpenAI-backed steps read `OPENAI_API_KEY` from the environment, or from a `.env`
file in the project root (git-ignored):

```
OPENAI_API_KEY=sk-...
```

If commands fail with `Failed to spawn` or a `VIRTUAL_ENV ... does not match` warning,
the venv was created at an old path: run `deactivate` (if a venv is active) and
`uv sync --reinstall`.

## Data

### Google Product Taxonomy

The category labels come from the Google Product Taxonomy (version with numeric IDs):

<https://www.google.com/basepages/producttype/taxonomy-with-ids.en-US.txt>

Save it to `data/raw/google_product_taxonomy.txt`:

```bash
curl -L -o data/raw/google_product_taxonomy.txt \
  https://www.google.com/basepages/producttype/taxonomy-with-ids.en-US.txt
```

The file starts with a version header, then has one category per line in the form `<id> - <Level 1> > <Level 2> > ...`:

```
# Google_Product_Taxonomy_Version: 2021-09-21
1 - Animals & Pet Supplies
3237 - Animals & Pet Supplies > Live Animals
2 - Animals & Pet Supplies > Pet Supplies
```

To format it as an indented tree (`*` marks leaf categories), written to `data/processed/taxonomy_tree.txt`:

```python
from retrieval_based_classification.paths import DATA_PROCESSED, DATA_RAW
from retrieval_based_classification.taxonomy import format_l1_summary, format_tree, parse_taxonomy

roots = parse_taxonomy(DATA_RAW / "google_product_taxonomy.txt")
(DATA_PROCESSED / "taxonomy_tree.txt").write_text(format_tree(roots))         # full tree
print(format_tree(roots, max_depth=1))                                          # top two levels only
(DATA_PROCESSED / "taxonomy_l1_l2.txt").write_text(format_l1_summary(roots))  # L1 + L2 summary
```

```
TAXONOMY:
[166] Apparel & Accessories
  [1604] Clothing
    [5322] Activewear
      [3951]* American Football Pants
      [5697] Bicycle Activewear
        [3128]* Bicycle Bibs
    ...
    [212]* Shirts & Tops
```

The LLM jobs send the full tree in their prompts and refuse to run if it doesn't list
exactly the categories in the raw file, so regenerate it (full depth) if the taxonomy changes.

### Shopify Product Catalogue

Labeled products come from [Shopify/product-catalogue](https://huggingface.co/datasets/Shopify/product-catalogue) (38,631 train / 9,658 test). Download the text columns only (no images, ~87 MB instead of ~9.5 GB):

```python
from retrieval_based_classification.data.shopify import download_shopify

download_shopify()           # writes data/raw/shopify_{train,test}.csv
download_shopify(["test"])   # one split only
```

Columns: `product_title`, `product_description`, `potential_product_categories` (JSON list), `ground_truth_brand`, `ground_truth_is_secondhand`, `ground_truth_category`. Load with `data.shopify.read_shopify_csv(split)` to decode the list column.

#### Mapping labels onto GPC

Shopify's product taxonomy extends Google's: only ~50% of `ground_truth_category` paths
appear verbatim in GPC. Each label is mapped to its deepest ancestor that exists in GPC:

```python
from retrieval_based_classification.data.shopify import label_shopify

for report in label_shopify().values():   # writes data/processed/shopify_{train,test}_gpc.csv
    print(report.summary())
```

This adds `gpc_id`, `gpc_path` and `gpc_levels_dropped` (0 = exact match; null `gpc_id`
= no GPC ancestor at all).

## Hard Negatives (contrastive training data)

For each Shopify product, an LLM picks 9 GPC categories that are wrong but easy to
confuse with the label: 3 siblings (`s`, same parent), 3 cousins (`c`, same top-level
branch, different parent) and 3 cross-branch (`x`, different top-level branch). Every
pick is validated against the taxonomy; invalid ones are dropped, so some rows have
fewer than 3 of a type.

Calls go to the OpenAI Responses API (`gpt-6.1-sol`, reasoning `low`) as regular
synchronous requests, many products per call. The static part of the prompt
(instructions + full taxonomy tree, ~47k tokens) comes first so it is cached across
calls; the batch of products is last. Config in `configs/negatives.yaml`
(`rows_per_request`, `concurrency`, `store`, ...).

Run `notebooks/llm_negatives.ipynb` (the job's code lives in the notebook): set `SPLIT` and
`LIMIT` in section 1 (e.g. `LIMIT = 200` for a pilot on a seeded sample, `SPLIT = "test"` for the
test split's separate files), preview in section 3 (no API calls), and run in section 4 (billed;
asks first; re-run to resume or retry).

Output in `data/processed/negatives/`: `{split}_negatives.jsonl` (one row per product:
`row_id`, `title`, `label_id`, `label_path`, `neg: {s, c, x}`) and `{split}_raw.jsonl`
(raw model output per call). The prompt is in
`src/retrieval_based_classification/negatives/prompt.py`.

**Both LLM jobs are resumable.** Results are appended per call; re-running skips rows
already written and retries failures. Ctrl-C cancels queued calls and saves the ones
in flight. They ask for confirmation before spending (`--yes` skips it).

## Title Translation (LLM)

About 40% of Shopify titles aren't English (German 8.7%, then French, Spanish, Italian, Dutch,
...), and the fine-tuned model scores about 18 points lower acc@1 on them (0.26 against 0.44
for English). `translate-*` translates titles into English with the same OpenAI client,
threading, resume and Ctrl-C handling as the other LLM jobs (`configs/translate.yaml`).

Run `notebooks/llm_translate.ipynb`: section 3 previews titles, batches and the first request
(no API calls); section 4 translates (billed; asks first; `LIMIT = 300` for a pilot; re-run to
resume or retry).

- **Each distinct title is translated once** across `shopify_train` and `shopify_test`.
- **The model returns the language code and the English title.** For English titles, and
  titles with nothing to translate (only brands and model numbers, code `xx`), it returns an
  empty `en`, so only real translations cost output tokens. Brands, model numbers, sizes and
  units are kept as written.
- **Dynamic batches:** a call holds up to `max_rows_per_request` titles or
  `max_chars_per_request` characters, whichever comes first. A call that fails in a way a
  smaller call could fix (cut off at `max_output_tokens`, bad JSON, refusal) is split in half
  and re-sent in the same run, down to `min_rows_per_request`. Rows a good call left out or
  got wrong are re-sent up to `max_attempts` times. Anything still missing is retried by the
  next run.
- **Output** in `data/processed/translations/`: `titles_en.jsonl` (validated, append-only),
  `titles_raw.jsonl` (raw output per call), `titles_en.csv` (`title, lang, title_en`, where
  `title_en` falls back to the title). In Python, `translate.translation_map()` gives
  `{original: English}`.

**English titles for fine-tuning.** `translate-negatives` copies the hard negatives with
`title_en`, `lang` and `levels_dropped` (how far the Shopify label was cut back to reach GPC) added
per row (joined on the exact title / row; no API calls). The notebooks use `levels_dropped` for
one-sided lineage masking (`mask_hierarchy="descendants"`, `ancestor_negatives`): for exact labels,
the gold's parent counts as a wrong answer, against parent drift. The
fine-tuning notebooks read `train_negatives_en.jsonl` and train on `title_en` by default
(`title_field` in the config; `"title"` for original titles). Evaluate those models with
`eval-retrieval --translated`, so test titles are English too.

Section 5 of `notebooks/llm_translate.ipynb` writes `data/processed/negatives/{split}_negatives_en.jsonl`
for train and test; then put it where the pods can get it:
```python
from retrieval_based_classification.data.hf_data import upload_files

upload_files(["train_negatives_en"])
```

## Sharing Data via Hugging Face

The LLM-generated contrastive data costs money to recreate, so it can be kept in a
**private** Hugging Face dataset repo and pulled onto any machine, e.g. a
RunPod pod for fine-tuning. Files and their paths in the repo are listed in
`configs/hf_data.yaml`; set `repo_id` there (or pass `--repo-id`).

Auth: `HF_TOKEN` in the environment or `.env`, or `uv run hf auth login`. Uploading
needs a write token, downloading a read token.

```python
from retrieval_based_classification.data.hf_data import download_files, upload_files

upload_files()                           # every listed file that exists locally, one commit (asks first)
upload_files(["train_negatives"])
download_files(["train_negatives"])      # on the pod: what fine-tuning needs
download_files(overwrite=True)           # replace local copies
```

The repo is created private if it doesn't exist, and uploads refuse to go to a public
repo while the config says `private: true`. Each upload also refreshes the repo's README
with the file list.

## Embedding Model

Titles and categories are embedded with **Qwen3-Embedding-0.6B**:

<https://huggingface.co/Qwen/Qwen3-Embedding-0.6B>

It downloads automatically from Hugging Face on first use (about 1.2 GB, cached in `~/.cache/huggingface`).

It's a decoder-style, asymmetric embedding model, so it's configured differently from BERT-style encoders:

| Setting | Value | Why |
|---|---|---|
| `pooling` | `last` | the last real token (the `<\|endoftext\|>` the tokenizer appends) summarizes the sequence; found via the attention mask, so padding side doesn't matter |
| `normalize` | `true` | L2-normalized, so cosine and dot product give the same ranking |
| `query_prefix` | `"Instruct: <task>\nQuery:"` | queries (product titles) get a task instruction |
| `passage_prefix` | `""` | documents (taxonomy categories) don't |
| dimension | 1024 (fp32) | |

The config used for the index, `configs/encoder.yaml`:

```yaml
table: qwen3-embedding-0.6B-1024D-default
encoder:
  model: Qwen/Qwen3-Embedding-0.6B
  pooling: last
  normalize: true
  query_prefix: "Instruct: Given an e-commerce product title or shopping search query, retrieve the Google Product Taxonomy category that best describes the product\nQuery:"
  passage_prefix: ""
  max_length: 128
  batch_size: 32
  device: auto
```

A title is embedded as the instruction followed directly by the title
(`...describes the product\nQuery:Yamaha YRGB-61 Great Bass Recorder`).

## Taxonomy Index (LanceDB)

Every GPC category (all 5,595, not just leaves) is one row, embedded from its full path
(`Home & Garden > Kitchen & Dining > ...`) as a passage. Search is exact cosine
similarity (no ANN index needed at this size).

```python
from retrieval_based_classification.index import build_taxonomy_index, load_index_config, search_categories

cfg = load_index_config("configs/encoder.yaml")
build_taxonomy_index(cfg)                   # builds the table named in configs/encoder.yaml
build_taxonomy_index(cfg, overwrite=True)   # rebuild it
search_categories(["orthopedic memory foam dog bed", "usb-c charging cable"], cfg, k=5)
```

Each encoder config names its own table, so several models live side by side in
`artifacts/lancedb/`. For a fine-tuned model, copy `configs/encoder.yaml` (e.g. to
`configs/encoder_ft.yaml`), point `model` at the checkpoint, give it a new `table` (e.g.
`qwen3-embedding-0.6B-1024D-ft-v1`) and pass `--config` to every command. Tables record
the encoder settings they were built with, and search refuses a table built with
different ones; a `<N>D` in the table name is checked against the model's dimension.

## Evaluation

`eval-retrieval` embeds every title (with the instruction), retrieves the top-k
categories from the index, and compares them with the gold GPC label. Runs locally; no
API calls.

```python
from retrieval_based_classification.evaluation import retrieval

retrieval("configs/encoder.yaml", translated=False, limit=200)            # quick check on a Shopify test sample
r = retrieval("configs/encoder.yaml", translated=False)                   # Shopify test (default dataset)
print(r.summary())
retrieval("configs/encoder_lora_v1.yaml", translated=False)               # score another index
retrieval("configs/encoder.yaml", translated=False, ks=(1, 5, 10, 50))   # recall cutoffs (largest = search depth)
# translated=True (the default) embeds the English titles; results go to <table>-en
```

**Comparing runs.** `eval-compare` re-scores the saved predictions of several configs on
the rows they all share (so a `--limit` sample and a full run are compared like for like)
and prints the metrics side by side with the change against the first (baseline) config:

```python
from retrieval_based_classification.evaluation import compare_runs

compare_runs(["qwen3-embedding-0.6B-1024D-default", "qwen3-embedding-0.6B-1024D-ft-llm-v1"], "shopify_test")
```

Shopify test is not for choosing checkpoints or settings; the notebook's validation split is.

**Oracle L1 routing** is back in the package: `retrieval(emb, routing="oracle")` (or `ORACLE_L1 = True`
in `eval_thin.ipynb`) ranks each title's gold top-level branch first, the upper bound of a two-stage
lookup; results go to `<table>[-en][-desc]-route-oracle-L1`, the same folders as the old `eval-route`
runs (and the same top-20 lists, checked on 1,000 rows).

**Retired experiments** (code, tests and their CLI commands moved to `src/trash/`, kept in git for
reference but not importable as is; the commands' source is in `src/trash/cli_experiments.py`):
parent-category prediction (`eval-parents`), routing the leaf search through a predicted top-level
category (`eval-route`, router mode; the oracle mode is ported, above), L1 routers (`eval-router`: leaf / kNN / probe) and the
two-stage LanceDB index (`index-router`, `eval-route --routing two-stage`). None raised recall:
with the masked full model the kNN router gets the top-level category right for 76.7% of test
titles (91.2% in its top 3), but it picks the gold branch first for only 2.8% of the titles the
flat search misses on branch, and the two-stage search scores R@20 0.769 vs 0.772 flat. Their
saved results stay in `artifacts/eval/`.

**Reranking.** `eval-rerank` shortlists each title's top-k with an embedding index, reorders
the shortlist with a cross-encoder (Qwen3-Reranker, `configs/reranker.yaml`), and scores the
new order with the same metrics. It prints the embedding-only numbers on the same rows and the
**recall ceiling** (gold in the top-k): reranked acc@1 can't exceed it.

```python
from retrieval_based_classification.evaluation import alpha_sweep, reranking

reranking("configs/encoder_full_v1.yaml", "configs/reranker.yaml", translated=False, alphas=[1.0], limit=500)
rr = reranking("configs/encoder_full_v1.yaml", "configs/reranker.yaml", translated=False, alphas=[1.0, 0.7])  # blend in the cosine score
alpha_sweep(rr)                                                                             # finer alphas, no model
reranking("configs/encoder_full_v1.yaml", "Qwen/Qwen3-Reranker-4B", translated=False)
```

- The reranker sees `<Instruct>` / `<Query>` (title) / `<Document>` (category path) and scores
  P("yes"). The instruction asks for the *most specific* category, against the parent drift
  of the fine-tuned embedders.
- Final score = `alpha * rerank + (1 - alpha) * cosine`. Each `--alpha` is written separately,
  and the reranker runs once. Tune alpha on validation data, not on test.
- Shortlists come from the saved `eval-retrieval` predictions when they're at least k deep
  for the same encoder and rows (`eval-retrieval` searches 20 deep by default); otherwise the titles are
  embedded and searched again.
- Results go to `artifacts/eval/<table>-rerank-<reranker>/<dataset>/`, in the same format as
  `eval-retrieval`, so `eval-compare` lines them up with embedding-only runs (pass the
  reranked folder name with `--table`, since it has no config file). The predictions
  also keep each candidate's rerank score, cosine, and original embedding rank.

**Reranker training data.** `rerank-data` turns the embedder's contrastive dataset
(`train_negatives_en.jsonl`, English titles) into one group per title for a listwise loss:
the gold plus ~15 negatives: 9 from the miners' top 30 (interleaved), the gold's parent and
grandparent, 3 LLM negatives (s/c/x), 1 random same-L1 category. Negatives follow the
embedder's one-sided masking: descendants of the gold are never negatives, and for cut-back
labels (`levels_dropped > 0`) neither are its ancestors. Brand-only titles (`lang xx`) and
titles also in Shopify test are dropped; 5% of titles go to `val_groups.jsonl`.

Two miners by default, the masked full model and the base model: the fine-tuned model saw
these train titles, so its own top-k on them is easier than at test time. `summary.json`
(and the printout) compares each miner's gold rank on train titles with its saved test run,
which shows how large that gap is. `--skip-top N` mines deeper instead.

```python
from pathlib import Path

from retrieval_based_classification.index import load_index_config
from retrieval_based_classification.data.rerank import GroupSpec, build_rerank_data

miners = [load_index_config(c) for c in ("configs/encoder_full_en_masking_v1.yaml", "configs/encoder.yaml")]
build_rerank_data(miners)                    # -> data/processed/rerank/{train,val}_groups.jsonl, summary.json
build_rerank_data(miners, out_dir=Path("/tmp/rerank-check"), limit=500)   # quick look first
```

**Reranker fine-tuning.** `notebooks/trash/finetune_reranker.ipynb` (Colab) and
`notebooks/trash/finetune_reranker_databricks.ipynb` (Databricks: groups read from a Unity Catalog
Volume, `VOLUME` in the config cell, run folder on the Volume, Hugging Face token pasted into
`HF_TOKEN` and kept out of the saved config) are built from
`notebooks/trash/build_reranker_notebook.py [colab|databricks|runpod] [lora|full]`; edit that and rebuild them.
`notebooks/trash/finetune_reranker_full.ipynb` (`... full`) trains every weight instead of LoRA (lr 2e-5,
best weights saved straight into `model/`, `save_optimizer=False` for ~2.4 GB weights-only
checkpoints; needs ~10 GB+ of GPU memory, so an L4/A100 rather than a T4).
`notebooks/trash/eval_reranker.ipynb` / `notebooks/trash/eval_reranker_runpod.ipynb` (deprecated; built by
`notebooks/trash/build_eval_reranker_notebook.py [colab|runpod]`) run `eval-rerank` on a Colab GPU or a
RunPod pod (zip and results on the network volume at `/workspace`) from a zip of the code, test data, translations and the saved
`--translated` retrieval run (the zip command is in its first cell); results land in the Drive
folder's `artifacts/eval/`, ready to copy back for `eval-compare` / `eval-blend`.
`notebooks/trash/finetune_reranker_full_runpod.ipynb` (`... runpod full`) is the same full fine-tune on
a RunPod GPU pod: project folder, groups, run folder and Hugging Face cache on the network
volume (`VOLUME = "/workspace"`, data under `<VOLUME>/retrieval-based-classification/`), token
from the pod's `HF_TOKEN` env var (a RunPod secret) or pasted into the config cell. The LoRA versions train LoRA on
Qwen3-Reranker-0.6B with those groups, on Colab like the embedder notebooks (Drive run
folder, resumable checkpoints). Same prompt and score as `QwenReranker` (checked in the
notebook); loss = listwise softmax over each group + a small pointwise yes/no term.
Validation is within held-out groups, next to each miner's own ordering (the fine-tuned
miner's is inflated: it saw those titles). The best adapter is merged, pushed to a private
Hub repo (`push_to_hub`, with `training/summary.json` and `history.jsonl`) and a
`reranker_<run>.yaml` is written. Test it on the real shortlists:

```python
from retrieval_based_classification.evaluation import reranking
from retrieval_based_classification.data.hf_data import upload_files

upload_files(["rerank_train", "rerank_val"])   # data for the training pods (hf_data_repo)
reranking("configs/encoder_full_en_masking_v1.yaml", "configs/reranker_<run>.yaml", translated=True, alphas=[1.0, 0.7])
```

`eval-rerank --translated` takes its shortlists from the `--translated` retrieval run
(`<table>-en`) and gives the reranker English titles; results go to `<table>-en-rerank-...`.
- Cost is titles × k reranker passes. Fine on a GPU; on the Mac use `--limit` while iterating,
  or `--device cuda` on a GPU machine with `dtype: bf16` in the config.

| Metric | Meaning |
|---|---|
| `acc@1`, `recall@k` | gold category is the top hit / in the top k |
| `mrr@k` | mean reciprocal rank of the gold category (0 if not retrieved) |
| `level{1,2,3}_acc@1` | top hit is in the gold's branch down to that level |
| `level1_acc@3` | one of the top 3 hits is in the gold's top-level branch |
| `top1_relation` | top hit is exact / an ancestor (too broad) / a descendant (too specific) / other |
| `hier_f1@1` | hierarchical F1 of the top hit over ancestor sets |

Metrics are also broken down by gold depth, top-level branch, and whether the gold
category appears in Shopify train. Results go to `artifacts/eval/<table>/<dataset>/`:
`metrics.json` and `predictions.jsonl` (top-k per title with the gold's rank, for error
analysis). A new run for the same table and dataset overwrites them.

## Fine-Tuning (LoRA, contrastive)

`notebooks/trash/finetune_lora.ipynb` fine-tunes Qwen3-Embedding-0.6B with LoRA on the hard
negatives. It is self-contained (a Jupyter notebook, meant for a GPU machine such as a
RunPod pod) and needs only the notebook and two data files: its first cell installs any
missing packages (pinned as in `requirements-finetune.txt`; an existing `torch` is never replaced).

**Method.** One encoder embeds titles (with the query instruction) and categories (full
path); only LoRA adapters train (r=16 on all attention/MLP projections). Each title is
contrasted (InfoNCE, τ=0.05) against the batch's unique candidate categories, i.e. every gold
plus every hard negative, with the gold's ancestors/descendants masked out. Each title gets 3
hard negatives per epoch (one sibling, cousin and cross-branch LLM pick; missing types are
filled from other LLM types, then from random taxonomy categories). Validation (5% of train)
uses the same metrics as `eval-retrieval`; the best adapter by MRR@10 is kept. Everything is
set in the notebook's config cell, including the ablation switches: `strategy`
(`llm` / `random` / `none`), `types`, `n_hard`, `mask_hierarchy`.

**Upload bundle** (keeps the paths the notebook expects):
```bash
zip -r rbc_finetune.zip notebooks/trash/finetune_lora.ipynb notebooks/trash/finetune_full.ipynb requirements-finetune.txt \
  data/processed/negatives/train_negatives.jsonl data/raw/google_product_taxonomy.txt
```
(or leave out the negatives and set `hf_data_repo` in the config to download them.)

**On the pod** (JupyterLab terminal):
```bash
cd /workspace && mkdir rbc && cd rbc && python -m zipfile -e ../rbc_finetune.zip .
export HF_HOME=/workspace/hf-cache        # keep the model download on the persistent disk
```
Open `notebooks/trash/finetune_lora.ipynb`, set `run_name` (and
`push_to_hub` if wanted), and Run All. Re-running the training cell resumes from the last
checkpoint; interrupting the kernel saves one first. Closing the browser doesn't stop the
kernel; section 9 re-plots from `history.jsonl`.

**Output** in `artifacts/models/<run_name>/`: `model/` (merged weights + tokenizer),
`best_adapter/`, `checkpoint-a/` + `checkpoint-b/` (resume state; `checkpoint.json` names the latest), `history.jsonl`, `summary.json`, and
`encoder_<run_name>.yaml`. Back on the Mac, copy the run folder to the same path (or use the
Hub repo), copy the YAML to `configs/`, then:
```python
from retrieval_based_classification.evaluation import retrieval

retrieval("configs/encoder_<run_name>.yaml", translated=False)   # builds the index if missing; Shopify test
```

**On Google Colab**: choose a GPU runtime and put
the data in a Drive folder with the same layout, `MyDrive/retrieval-based-classification/data/raw/google_product_taxonomy.txt`
and `MyDrive/retrieval-based-classification/data/processed/negatives/train_negatives.jsonl`. You can skip the negatives
if you set `hf_data_repo` and add `HF_TOKEN` in Colab Secrets. Then open the notebook and
Run All. It installs only what Colab lacks (`peft`, and `transformers` if older than 5),
mounts Drive, and writes the run folder to `MyDrive/retrieval-based-classification/artifacts/models/<run_name>/`, so a
disconnect loses at most the steps since the last checkpoint. Re-open and Run All to resume.
Checkpoints alternate between `checkpoint-a/` and `checkpoint-b/` and are overwritten in
place, so Drive's trash doesn't fill up. Run the last cell (flush Drive) before ending the
session. Change the folder with `drive_dir`; set `use_drive=False` to keep everything on
Colab's local disk.

For a quick headless smoke test, any config key can be overridden with
`FT_CFG_OVERRIDES='{"limit": 500, "epochs": 1}'` in the environment.

### Full fine-tuning

`notebooks/trash/finetune_full.ipynb` trains every weight instead of LoRA adapters. Everything else
is identical to the LoRA notebook: the same data files, Colab/Drive setup, paths, negatives,
validation, training loop, resume, and export (`model/` + `encoder_<run_name>.yaml`, optional
`push_to_hub`), so runs of the two are directly comparable. Differences:

| | LoRA | Full |
|---|---|---|
| trainable | adapters (~1–2% of weights) | all ~0.6B (`freeze_embeddings=True` keeps the ~155M token embeddings fixed) |
| default `lr` | 1e-4 | 2e-5 |
| GPU memory before activations | ~3 GB | ~10 GB (fp32 weights + grads + AdamW) |
| one checkpoint | tens of MB | ~7 GB (~2.4 GB with `save_optimizer=False`) |
| run folder on Drive | ~3 GB | ~17 GB (~7 GB with `save_optimizer=False`) |
| best weights | `best_adapter/`, merged at export | saved straight into `model/` |
| default `eval_every` / `save_every` | 100 / 100 | 200 / 400 |

A free 15 GB Drive is too small for full checkpoints with optimizer state; use
`save_optimizer=False` (resuming then restarts AdamW's moments) or a RunPod volume. It doesn't
need `peft`. Checkpoints store the run settings as `run_config.json`, since `config.json` is the
model's own file there.

Both notebooks are generated from one script; edit it, not the `.ipynb` files, then rebuild:
```bash
python3 notebooks/trash/build_finetune_notebooks.py lora   # -> notebooks/trash/finetune_lora.ipynb
python3 notebooks/trash/build_finetune_notebooks.py full   # -> notebooks/trash/finetune_full.ipynb
```

### Training package (thin notebooks, RunPod)

The fine-tuning code also lives in `src/retrieval_based_classification/training/`, so a run is a
few calls instead of a self-contained notebook. Same behaviour as the notebooks above (ported
task logic, tested end to end on tiny models); built for a RunPod pod with a CUDA bf16 GPU and the
network volume at `/workspace`:

| module | what |
|---|---|
| `runtime` | `setup()`: checks GPU + bf16, the volume and `HF_TOKEN`; HF cache on the volume; seeding |
| `models` | Qwen3 embedding / reranker at 0.6B, 4B, 8B, LoRA or full; memory check; same outputs as the inference classes |
| `tasks` | `RerankTask` (listwise + pointwise) and `EmbedTask` (InfoNCE, hard negatives, hierarchy masking) |
| `loop`, `checkpoints` | training loop; two-slot checkpoints, history, best weights, exact resume (also on Databricks Volumes) |
| `run` | `RunConfig` + `Run`: build, `train()`, `plot()`, `export()` |
| `export` | merge LoRA, check against `QwenReranker` / `TorchEncoder`, push to the Hub, write the CLI yaml, build the index |

```python
rt = setup()
cfg = RunConfig("rerank-4b-lora-v1", ModelConfig("reranker", "4B", "lora"), RerankTaskConfig(hf_data_repo="swu612/retrieval-based-classification"))
run = Run(cfg, rt); run.train(); run.plot(); run.export(push_to_hub="swu612/rbc-qwen3-reranker-4b-lora-v1")
```

`notebooks/train_reranker_thin.ipynb` and `notebooks/train_embedder_thin.ipynb` (built by
`notebooks/build_thin_notebooks.py`) wrap exactly this: install, setup, the settings cell, build,
train, results, export. Each ends with an evaluation on Shopify test.

**Evaluation package** (`retrieval_based_classification.evaluation`): `prepare_data()` (taxonomy,
labelled rows, translations from the HF dataset repo), `embedder(model, size, tag)` (any Hub model,
its own index), `retrieval(...)`, `reranking(...)`, `alpha_sweep(...)`, `compare_runs(...)`: the
same metrics and `artifacts/eval/` folders as all earlier runs.
`notebooks/eval_thin.ipynb` evaluates a list of embedders and rerankers from the Hub on a RunPod
pod (models cached under `HF_HOME` on the volume). Upload the labelled rows once so the pod scores
exactly the same rows: `data.hf_data.upload_files(["shopify_test_gpc", "shopify_train_gpc"])`. The project folder must be on the volume (`/workspace/retrieval-based-classification`);
set `HF_TOKEN` (RunPod secret) and `HF_HOME=/workspace/.cache/huggingface` on the pod. Indexes per
embedder: `retrieval_based_classification.index.EmbeddingIndex`.

## Notebooks

| notebook | what |
|---|---|
| `notebooks/train_reranker_thin.ipynb` | reranker fine-tuning on RunPod via `retrieval_based_classification.training` |
| `notebooks/train_embedder_thin.ipynb` | embedder fine-tuning on RunPod via the same package |
| `notebooks/rerank_data.ipynb` | builds the reranker training groups (`data.rerank`); no API calls |
| `notebooks/eval_thin.ipynb` | Hub embedders + rerankers on Shopify test via `retrieval_based_classification.evaluation` |
| `notebooks/eda.ipynb` | data exploration: GPC label distribution in Shopify train / test |
| `notebooks/llm_negatives.ipynb` | LLM hard negatives (OpenAI, billed); the job's code is in the notebook |
| `notebooks/llm_translate.ipynb` | LLM title translation (billed) + English titles for the negatives |
| `notebooks/llm_negatives_desc.ipynb` | the hard-negatives job with the product description in the prompt -> `{split}_negatives_desc.jsonl` |
| `notebooks/llm_translate_desc.ipynb` | title + description translation in batches; section 5 builds the contrastive dataset `{split}_negatives_desc_en.jsonl` |
| `notebooks/miss_analysis.ipynb` | why a saved retrieval run misses: causes, tags, recall if fixed |
| `notebooks/label_audit.ipynb` | flags suspect / too-broad labels with the base model; writes a CSV |

The four thin notebooks (training, evaluation, rerank data) are generated (edit `notebooks/build_thin_notebooks.py` and run it); the
others are edited directly. The LLM-job and analysis notebooks hold their own code (moved out of
`src/`, which keeps only reusable modules); their old module versions and tests are in `src/trash/`.

**Deprecated:** the self-contained notebooks (Colab / Databricks / RunPod fine-tuning, bundle-based
evaluation) and their builders are in `notebooks/trash/`. They still work and produced the v1
models, but their logic is duplicated in the package and they get no further fixes; sections above
that mention them describe those earlier runs.

Open them with Jupyter from the project root, so `retrieval_based_classification` imports and
relative paths work:

```bash
uv run jupyter lab notebooks/eda.ipynb
```

## Project Layout

```
configs/                     encoder*.yaml, reranker.yaml, negatives.yaml, translate.yaml, hf_data.yaml, data/*.yaml
data/raw/                    taxonomy (tracked), Shopify downloads (ignored)
data/processed/              taxonomy tree, mapped datasets, LLM outputs (ignored)
artifacts/                   lancedb/, eval/, models/, sample requests (ignored)
notebooks/                   thin RunPod notebooks (train_*_thin, eval_thin; built by build_thin_notebooks.py), eda.ipynb,
                             llm_negatives / llm_translate (LLM data jobs), miss_analysis, label_audit;
                             trash/ = the old self-contained notebooks (deprecated)
src/retrieval_based_classification/
  paths.py                   project folders (data/, artifacts/, configs/), found from the package location
  taxonomy/                  parse / format the GPC taxonomy (tree.py)
  encoders/                  embedding model wrapper (Qwen3-Embedding)
  reranker/                  Qwen3-Reranker cross-encoder and its prompt (qwen.py)
  index/                     LanceDB taxonomy tables: format, build, search (tables.py), cached vectors
                             (vectors.py), one table per embedder (embedding_index.py)
  data/                      Shopify download + GPC labels (shopify/), product text (product_text.py),
                             reranker training groups (rerank.py), HF dataset upload / download (hf_data.py)
  evaluation/                metrics engine (metrics.py), the notebook API (api.py), oracle L1 routing (routing.py)
  training/                  fine-tuning package (runtime, models, tasks, loop, checkpoints, export)
src/trash/                   retired code (tracked, not importable): the rbc CLI, L1 routers / two-stage / parent prediction,
                             and the modules now living in notebooks (negatives, translate, misses, label_audit)
tests/
```

## Tests

```bash
uv run python -m pytest -m "not slow"             # fast: no model, no API calls
uv run python -m pytest                           # all, including Qwen3-Embedding-0.6B
RBC_TEST_DEVICE=mps uv run python -m pytest       # run model tests on Apple GPU (default: cpu)
```

The LLM jobs are tested with fake clients; nothing in the test suite calls the OpenAI API.
