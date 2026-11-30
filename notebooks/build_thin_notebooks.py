"""Builds the thin RunPod training notebooks: a few cells calling ``retrieval_based_classification.training``.

    python notebooks/build_thin_notebooks.py            # -> train_reranker_thin, train_embedder_thin, eval_thin, rerank_data (.ipynb)

All the logic lives in the package (runtime, models, tasks, loop, checkpoints, export,
report); the notebooks only hold the run settings. Edit this file, not the .ipynb files.
"""

import json
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINS = {"transformers": "5.23.0", "peft": "0.22.0", "safetensors": "0.8.0", "huggingface-hub": "2.4.0",
        "numpy": "2.5.5", "polars": "2.1.0", "pyarrow": "26.0.1", "lancedb": "0.41.0", "pyyaml": "6.0.3",
        "tqdm": "4.70.1", "matplotlib": "3.11.2", "ipywidgets": "8.1.9"}


def build(kind: str) -> list[tuple[str, str]]:
    rr = kind == "reranker"
    cells: list[tuple[str, str]] = []

    def md(s):
        cells.append(("markdown", textwrap.dedent(s).strip("\n")))

    def code(s):
        cells.append(("code", textwrap.dedent(s).strip("\n")))

    title = "Reranker" if rr else "Embedder"
    md(f'''
    # {title} fine-tuning on RunPod (thin notebook)

    Everything runs in the project package (`retrieval_based_classification.training`): RunPod checks,
    the model (Qwen3-{title} 0.6B / 4B / 8B, LoRA or full), the {"reranker" if rr else "contrastive"} task,
    the training loop, two-slot checkpoints and resume, export and plots. This notebook only holds the
    settings (section 2).

    **Pod:** a GPU with bf16 (A40, L40S, RTX 4090, A100, H100) from a PyTorch template, with the
    network volume at `/workspace`. Set two environment variables on the pod: `HF_TOKEN` =
    `{{{{ RUNPOD_SECRET_HF_TOKEN }}}}` (a RunPod secret) and `HF_HOME` = `/workspace/.cache/huggingface`.

    **Project:** the repository at `/workspace/retrieval-based-classification` (git clone, or upload
    and unzip it). Data: {"`data/processed/rerank/{train,val}_groups.jsonl`" if rr else "`data/processed/negatives/train_negatives_en.jsonl` and `data/raw/google_product_taxonomy.txt`"}
    in that folder, or downloaded from `hf_data_repo`.

    **Resume:** re-run all cells on any pod with the same volume: training continues from the latest
    checkpoint in `artifacts/models/<run_name>/`. Stopping the training cell saves a checkpoint first.
    ''')

    md("## 0. Install\nThe project package from the volume (no dependencies), plus the pinned libraries it needs.")
    code(f'''
    import subprocess, sys

    PROJECT = "/workspace/retrieval-based-classification"
    PINS = {json.dumps(PINS)}
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *[f"{{p}}=={{v}}" for p, v in PINS.items()]])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", PROJECT])
    print("installed; if this was the first install in this kernel, restart it and run from section 1")
    ''')

    md("## 1. Setup\nChecks the pod (CUDA + bf16 GPU, the volume, `HF_TOKEN`), puts the Hugging Face cache on the volume, seeds.")
    code('''
    import os
    os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")  # before anything imports transformers

    from retrieval_based_classification.training import setup

    rt = setup(volume="/workspace", seed=0)  # prints the GPU, volume and cache
    ''')

    md("## 2. Run settings\nThe only cell to edit. Give every run its own `run_name`; changing settings of an existing run is refused on resume (except epochs, eval/save/log cadence, `push_to_hub`).")
    if rr:
        code('''
        from retrieval_based_classification.training import (LoopConfig, ModelConfig, RerankTaskConfig, RunConfig,
                                                             description_settings)

        USE_DESCRIPTION = False              # True: English title + description (groups from rerank_data.ipynb
                                             # with USE_DESCRIPTION = True); give the run its own run_name
        MODEL_TEXT, TASK_TEXT = description_settings(USE_DESCRIPTION, "reranker")

        cfg = RunConfig(
            run_name="rerank-0.6b-lora-en-v2",
            model=ModelConfig(
                kind="reranker",
                size="0.6B",                 # "0.6B" | "4B" | "8B"
                method="lora",               # "lora" | "full" (full 4B needs an 80 GB GPU; full 8B doesn't fit)
                # lora_r=16, lora_alpha=32, lora_dropout=0.05, freeze_embeddings=False,
                **MODEL_TEXT,                # the instruction for USE_DESCRIPTION
            ),
            task=RerankTaskConfig(
                **TASK_TEXT,                 # text, description_field and the groups files for USE_DESCRIPTION
                hf_data_repo="swu612/retrieval-based-classification",  # downloads the groups if missing
                group_size=16,
                groups_per_batch=4,          # x group_size pairs per forward pass; lower for 4B / 8B
                pointwise_weight=0.1,
                val_limit=600,
            ),
            loop=LoopConfig(epochs=1, grad_accum=2, eval_every=300, save_every=300, log_every=10,
                            select_metric="acc@1", early_stop_patience=None),
            lr=None,                         # None: 1e-4 LoRA / 2e-5 full
            save_optimizer=True,             # False: weights-only checkpoints (much smaller for full 4B/8B)
            root="/workspace/retrieval-based-classification",
            push_to_hub="swu612/rbc-qwen3-reranker-0.6b-lora-en-v2",   # private; None = don't push
        )
        cfg.to_dict()
        ''')
    else:
        code('''
        from retrieval_based_classification.training import (EmbedTaskConfig, LoopConfig, ModelConfig, RunConfig,
                                                             description_settings)

        USE_DESCRIPTION = False              # True: English title + description (train_negatives_desc_en.jsonl);
                                             # give the run its own run_name
        MODEL_TEXT, TASK_TEXT = description_settings(USE_DESCRIPTION, "embedding")

        cfg = RunConfig(
            run_name="emb-0.6b-full-en-v2",
            model=ModelConfig(
                kind="embedding",
                size="0.6B",                 # "0.6B" | "4B" | "8B"
                method="full",               # "lora" | "full" (full 4B needs an 80 GB GPU; full 8B doesn't fit)
                lora_dropout=0.0,            # the embedder notebooks used 0.0
                **MODEL_TEXT,                # the query instruction for USE_DESCRIPTION
            ),
            task=EmbedTaskConfig(
                **TASK_TEXT,                 # text, description_field and the negatives file for USE_DESCRIPTION
                hf_data_repo="swu612/retrieval-based-classification",  # downloads negatives + taxonomy if missing
                batch_size=64,
                temperature=0.05,
                mask_hierarchy="descendants",
                ancestor_negatives=1,
            ),
            loop=LoopConfig(epochs=2, eval_every=200, save_every=400, log_every=10, select_metric="mrr@10"),
            lr=None,                         # None: 1e-4 LoRA / 2e-5 full
            save_optimizer=True,
            root="/workspace/retrieval-based-classification",
            push_to_hub="swu612/rbc-qwen3-emb-0.6b-full-en-v2",   # private; None = don't push
        )
        cfg.to_dict()
        ''')

    md("## 3. Build\nModel, data, optimizer, scheduler and checkpoint hooks. Checks the memory estimate against the GPU first.")
    code('''
    from retrieval_based_classification.training import Run

    run = Run(cfg, rt)  # prints the model, data and step count
    ''')

    md("## 4. Train\nResumes from the latest checkpoint if there is one. Stop the cell to pause (a checkpoint is saved); run it again to continue. Every message also goes to `<run>/train.log` (timestamped), metrics to `history.jsonl`: `tail -f` either from a pod terminal.")
    code("state = run.train()")

    md("## 5. Results\nFrom `history.jsonl`, so this also works after a reconnect.")
    code('''
    from retrieval_based_classification.training import summary_table

    print(summary_table(run.run_dir, cfg.loop.select_metric))
    run.plot(save=run.run_dir / "curves.png");
    ''')

    md("## 6. Export\nBest weights -> `<run>/model/` (LoRA merged), checked against the project's inference code, pushed to `push_to_hub`, plus a config yaml for the CLI" + ("" if rr else " and the model's LanceDB index") + ".")
    if rr:
        code('''
        out = run.export()
        out
        ''')
    else:
        code('''
        out = run.export(index_db=f"{cfg.root}/artifacts/lancedb")  # also builds this model's index
        out
        ''')

    md("## 7. Evaluate on Shopify test\nFrees the training model, then scores the exported model with the project's evaluation (same metrics and `artifacts/eval/` folders as the CLI). Data (labelled test rows, translations) comes from the HF dataset repo if missing.")
    if rr:
        code('''
        from retrieval_based_classification.evaluation import alpha_sweep, prepare_data, reranking, retrieval

        run.release()
        SHORTLISTS = "configs/encoder_full_en_masking_v1.yaml"   # the embedder whose top 20 is reranked
        prepare_data(cfg.root, hf_data_repo=cfg.task.hf_data_repo)
        print(retrieval(SHORTLISTS, translated=True, root=cfg.root).summary())   # shortlists (+ its index if missing)
        rr = reranking(SHORTLISTS, out["config"], translated=True, alphas=[1.0, 0.7, 0.5, 0.3], root=cfg.root)
        print(rr.summary())
        alpha_sweep(rr)
        ''')
    else:
        code('''
        from retrieval_based_classification.evaluation import compare_runs, prepare_data, retrieval

        run.release()
        prepare_data(cfg.root, hf_data_repo=cfg.task.hf_data_repo)
        r = retrieval(out["config"], translated=True, root=cfg.root)
        print(r.summary())
        # Side by side with earlier runs (their results folders must be in artifacts/eval), e.g.:
        # compare_runs(["qwen3-embedding-0.6B-1024D-full-llm-en-masking-v1-en", r.table], root=cfg.root)
        ''')
    return cells


def build_eval() -> list[tuple[str, str]]:
    cells: list[tuple[str, str]] = []

    def md(x):
        cells.append(("markdown", textwrap.dedent(x).strip("\n")))

    def code(x):
        cells.append(("code", textwrap.dedent(x).strip("\n")))

    md('''
    # Evaluation on Shopify test (thin notebook, RunPod or local)

    Embedders and rerankers from the Hugging Face Hub (downloaded once into `HF_HOME` on the volume),
    scored with the project's evaluation (`retrieval_based_classification.evaluation`): metrics and
    predictions in `artifacts/eval/<table>/<dataset>/`, the same folders as all earlier runs, so
    `compare_runs` puts old and new side by side. Each embedder gets its own LanceDB table (built on
    first use).

    **Pod:** a GPU pod with the network volume at `/workspace`; env vars `HF_TOKEN` =
    `{{ RUNPOD_SECRET_HF_TOKEN }}` and `HF_HOME` = `/workspace/.cache/huggingface`. **Project** at
    `/workspace/retrieval-based-classification`. Edit section 2 only.

    **Local:** the same notebook from the project's checkout (`uv run jupyter lab`): sections 0 and 1 see
    there's no `/workspace` and skip the pod install and checks; models go to your usual Hugging Face cache
    and everything else to this checkout. Encoding is slower on a laptop: try `LIMIT = 1000` first.
    ''')
    md("## 0. Install (RunPod only)\nOn a pod: the project package from the volume (no dependencies), plus the pinned libraries it needs. Locally it does nothing: `uv sync` already installed everything.")
    code(f'''
    import os, subprocess, sys

    ON_POD = os.path.isdir("/workspace")   # RunPod: the network volume; otherwise a local checkout
    if ON_POD:
        PROJECT = "/workspace/retrieval-based-classification"
        PINS = {json.dumps(PINS)}
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *[f"{{p}}=={{v}}" for p, v in PINS.items()]])
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", PROJECT])
        print("installed; if this was the first install in this kernel, restart it and run from section 1")
    else:
        print(f"local ({{sys.executable}}): nothing to install; `uv sync` has the project and its dependencies")
    ''')
    md("## 1. Setup\nOn a pod: checks the GPU (CUDA + bf16), the volume and `HF_TOKEN`, and puts the Hugging Face cache on the volume, so models download once. Locally: seeds and shows the device.")
    code('''
    import os
    ON_POD = os.path.isdir("/workspace")   # again: a kernel restart after section 0 forgets it

    if ON_POD:
        os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")  # before anything imports transformers
        from retrieval_based_classification.evaluation import setup

        rt = setup(volume="/workspace", seed=0)
    else:
        import torch

        from retrieval_based_classification.training.runtime import seed_everything

        seed_everything(0)
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"local: device {device}, Hugging Face cache {os.environ.get('HF_HOME', '~/.cache/huggingface')}")
    ''')
    md("## 2. Settings\nThe only cell to edit. Embedders: Hub id or folder + size + a table tag (or a config yaml path). Rerankers: Hub ids, folders or yaml paths.")
    code('''
    from retrieval_based_classification.evaluation import embedder

    ROOT = "/workspace/retrieval-based-classification" if ON_POD else None   # None: this checkout
    HF_DATA_REPO = "swu612/retrieval-based-classification"   # labelled test rows, translations, taxonomy
    DATASET = "shopify_test"
    TRANSLATED = True          # embed / rerank the English text
    USE_DESCRIPTION = False    # True: title + description (English, own tables and instructions); list models
                               # trained with USE_DESCRIPTION = True below
    TEXT = "title_desc" if USE_DESCRIPTION else "title"
    LIMIT = None               # e.g. 1000: a seeded sample (the same rows as the CLI's --limit 1000)
    ORACLE_L1 = False          # True: also section 4b, each embedder with its gold top-level branch ranked
                               # first (the upper bound of a two-stage lookup; uses the labels)

    EMBEDDERS = {              # name -> embedder; each has its own LanceDB table
        "base-0.6B": embedder("Qwen/Qwen3-Embedding-0.6B", size="0.6B", tag="default", text=TEXT),
        "masked-full-0.6B": embedder("swu612/rbc-qwen3-emb-full-en-masking-v1", size="0.6B",
                                     tag="full-llm-en-masking-v1", text=TEXT),
        # "base-4B": embedder("Qwen/Qwen3-Embedding-4B", size="4B", tag="default", text=TEXT),
    }
    SHORTLISTS = "masked-full-0.6B"   # whose top K the rerankers reorder
    RERANKERS = [                      # evaluated one after another
        "swu612/rbc-qwen3-reranker-lora-en-v1",
        "swu612/rbc-qwen3-reranker-full-en-v1",
        # "Qwen/Qwen3-Reranker-4B",
    ]
    ALPHAS = [1.0, 0.7, 0.5, 0.3]      # final = alpha * P(yes) + (1 - alpha) * cosine
    K = 20
    ''')
    md("## 3. Data\nTaxonomy, labelled Shopify rows and title translations into the project folder (from `HF_DATA_REPO`; labelled rows not in the repo are rebuilt from Shopify's public dataset).")
    code('''
    from retrieval_based_classification.evaluation import prepare_data

    prepare_data(ROOT, hf_data_repo=HF_DATA_REPO)
    ''')
    md("## 4. Retrieval\nEach embedder: build its index if missing, embed the titles, score the top 20.")
    code('''
    from retrieval_based_classification.evaluation import compare_runs, retrieval

    RETRIEVAL = {}
    for name, emb in EMBEDDERS.items():
        RETRIEVAL[name] = retrieval(emb, DATASET, translated=TRANSLATED, text=TEXT, limit=LIMIT, root=ROOT)
        print(f"\\n=== {name}\\n" + RETRIEVAL[name].summary())
    if len(RETRIEVAL) > 1:   # side by side needs two runs or more
        display(compare_runs([r.table for r in RETRIEVAL.values()], DATASET, root=ROOT))
    ''')
    md("## 4b. Oracle L1 routing (optional, `ORACLE_L1 = True`)\nThe same embedders with each title's **gold** top-level (L1) branch ranked first: the most a perfect L1 router could add over flat search. It uses the test labels, so it's an upper bound, not a usable model. Results go to `<table>[-en][-desc]-route-oracle-L1`, next to the flat runs.")
    code('''
    ORACLE = {}
    if ORACLE_L1:
        for name, emb in EMBEDDERS.items():
            ORACLE[name] = retrieval(emb, DATASET, translated=TRANSLATED, text=TEXT, limit=LIMIT, root=ROOT,
                                     routing="oracle")
            print(f"\\n=== {name} (oracle L1)\\n" + ORACLE[name].summary())
        display(compare_runs([r.table for r in RETRIEVAL.values()] + [r.table for r in ORACLE.values()],
                             DATASET, root=ROOT))
    else:
        print("ORACLE_L1 = False: skipped")
    ''')
    md("## 5. Reranking\nEach reranker reorders the shortlisting embedder's top K (from its retrieval run above); one reranker pass gives every alpha. Then a finer alpha sweep without the model.")
    code('''
    from retrieval_based_classification.evaluation import alpha_sweep, reranking

    RERANK = {}
    for model in RERANKERS:
        RERANK[model] = reranking(EMBEDDERS[SHORTLISTS], model, DATASET, translated=TRANSLATED, text=TEXT,
                                  alphas=ALPHAS, k=K, limit=LIMIT, root=ROOT)
        print(f"\\n=== {model}\\n" + RERANK[model].summary())
    ''')
    code('''
    for model, rr in RERANK.items():
        print(model)
        display(alpha_sweep(rr))
    ''')
    md("## 6. Everything side by side\nOn the rows all runs share. Results stay in `artifacts/eval/` on the volume; to take them home: `tar czf eval.tgz -C /workspace/retrieval-based-classification artifacts/eval`.")
    code('''
    tables = ([r.table for r in RETRIEVAL.values()] + [r.table for r in ORACLE.values()]
              + [m["table"] for rr in RERANK.values() for m in rr.results])
    display(compare_runs(tables, DATASET, root=ROOT)) if len(tables) > 1 else print("one run only: nothing to compare")
    ''')
    return cells


def build_rerank_data() -> list[tuple[str, str]]:
    cells: list[tuple[str, str]] = []

    def md(x):
        cells.append(("markdown", textwrap.dedent(x).strip("\n")))

    def code(x):
        cells.append(("code", textwrap.dedent(x).strip("\n")))

    md('''
    # Reranker training data (thin notebook)

    Builds the groups `train_reranker_thin.ipynb` trains on (`retrieval_based_classification.data.rerank`):
    one group per Shopify-train title, the gold plus ~15 negatives: the **miners'** top categories
    (embedders whose index exists or is built here), the gold's ancestors (exact labels only), the
    LLM's s/c/x picks from the contrastive dataset, and a random same-branch category. Categories that
    may also be correct are never negatives. Writes `data/processed/rerank/{train,val}_groups.jsonl` and
    `summary.json`. No API calls; runs locally (`uv run jupyter lab`) or on a pod.

    The summary's **gold rank by miner** compares train titles with test titles: a big gap means that
    miner memorised train (the fine-tuned embedder does), which is why the base model mines too.
    ''')
    md("## 0. Install (RunPod only)\nOn a pod: the project package from the volume plus the pinned libraries. Locally skip it (`uv sync` has everything).")
    code(f'''
    import subprocess, sys

    PROJECT = "/workspace/retrieval-based-classification"
    PINS = {json.dumps(PINS)}
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *[f"{{p}}=={{v}}" for p, v in PINS.items()]])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", PROJECT])
    ''')
    md("## 1. Settings\nThe only cell to edit.")
    code('''
    import os
    if os.path.isdir("/workspace"):
        os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")  # model downloads on the volume

    from retrieval_based_classification.data.rerank import GroupSpec
    from retrieval_based_classification.evaluation import Paths
    from retrieval_based_classification.paths import PROJECT_ROOT

    P = Paths(PROJECT_ROOT)                     # or Paths(Path("/workspace/retrieval-based-classification"))
    HF_DATA_REPO = "swu612/retrieval-based-classification"   # missing inputs come from here
    MINERS = [                                  # encoder configs whose top categories become "retriever" negatives
        "configs/encoder_full_en_masking_v1.yaml",   # the fine-tuned embedder whose shortlists get reranked
        "configs/encoder.yaml",                      # the base model: hard negatives it didn't memorise
    ]
    USE_DESCRIPTION = False                     # True: groups carry the English descriptions, for a title + description
                                                # reranker (train_reranker_thin with USE_DESCRIPTION = True)
    NEGATIVES = P.processed / "negatives" / ("train_negatives_desc_en.jsonl" if USE_DESCRIPTION else "train_negatives_en.jsonl")
    OUT_DIR = P.processed / ("rerank_desc" if USE_DESCRIPTION else "rerank")
    SPEC = GroupSpec(
        n_retriever=9,          # negatives from the miners' top `depth` (interleaved rank by rank)
        n_ancestor=2,           # the gold's parent, grandparent (exact labels only)
        n_llm=3,                # LLM negatives, one per type (s / c / x) first
        n_easy=1,               # a random category from the gold's top-level branch
        depth=30,
        skip_top=0,             # skip each miner's first N non-gold candidates (mine deeper)
        val_frac=0.05,          # share of titles in val_groups.jsonl (split by title)
        keep_brand_only=False,  # keep titles with nothing to translate (brand / model codes)
        seed=0,
    )
    LIMIT = None                # e.g. 500 with OUT_DIR = Path("/tmp/rerank-check"): a quick look first
    UPLOAD = False              # True: push the groups to HF_DATA_REPO for the training pods
    OVERWRITE = False           # the default OUT_DIR holds the groups the v1 rerankers trained on: set a new
                                # OUT_DIR (e.g. P.processed / "rerank_v2"), or True to replace them
    ''')
    md("## 2. Inputs\nTaxonomy, labelled Shopify rows (titles that also occur in test are dropped) and the contrastive dataset, downloaded if missing.")
    code('''
    from retrieval_based_classification.evaluation import prepare_data
    from retrieval_based_classification.data.hf_data import download_files

    prepare_data(P, hf_data_repo=HF_DATA_REPO, translations=False)
    if not NEGATIVES.exists():
        if USE_DESCRIPTION:
            download_files(["negatives_en_train"], repo_id=HF_DATA_REPO, root=P.root, tag="desc")
        else:
            download_files(["train_negatives_en"], repo_id=HF_DATA_REPO, root=P.root)
    ''')
    md("## 3. Miner indexes\nEach miner needs its LanceDB taxonomy table; built here if missing (embeds 5,595 categories).")
    code('''
    from retrieval_based_classification.evaluation import ensure_index

    INDEXES = [ensure_index(m, root=P) for m in MINERS]
    [c.table for c in INDEXES]
    ''')
    md("## 4. Build the groups\nEmbeds the train titles with each miner (cached under `artifacts/embeddings/`), then writes the groups.")
    code('''
    from retrieval_based_classification.data.rerank import build_rerank_data

    if (OUT_DIR / "train_groups.jsonl").exists() and not OVERWRITE:
        raise FileExistsError(f"{OUT_DIR} already has groups: set a new OUT_DIR, or OVERWRITE = True to replace them")
    s = build_rerank_data(INDEXES, NEGATIVES, OUT_DIR, SPEC, P.taxonomy, P.lancedb, P.processed, P.eval_dir, limit=LIMIT)
    print(f"{s['rows_used']:,} titles used | dropped {s['dropped']} | groups {s['groups']} | exact labels {s['exact_labels']:,}")
    print(f"negatives per group {s['negatives_per_group']} | sources {s['negative_sources']}")
    print("gold rank by miner (train titles vs test titles; a big gap = the miner memorised train):")
    for m, v in s["gold_rank_by_miner"].items():
        tr, te = v["train_titles"], v["test_titles"]
        test = f"acc@1 {te['acc@1']:.3f}  R@20 {te['recall@20']:.3f}" if te else "no saved test run (evaluation.retrieval first)"
        print(f"  {m}\\n    train acc@1 {tr['acc@1']:.3f}  R@20 {tr['recall@20']:.3f} | test {test}")
    print(f"-> {s['outputs']['train']}, {s['outputs']['val']}, summary.json")
    ''')
    md("## 5. Upload (optional)\nThe training notebook downloads the groups from `HF_DATA_REPO` when they aren't on the pod.")
    code('''
    from retrieval_based_classification.data.hf_data import upload_files

    if UPLOAD:
        prefix = "rerank_desc" if USE_DESCRIPTION else "rerank"
        names = [f"{prefix}_train", f"{prefix}_val", f"{prefix}_summary"]
        upload_files(names, repo_id=HF_DATA_REPO, root=P.root)
    ''')
    return cells


def write(cells: list[tuple[str, str]], out: Path) -> None:
    nb_cells = []
    for kind, src in cells:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell |= {"execution_count": None, "outputs": []}
        nb_cells.append(cell)
    nb = {"cells": nb_cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.12"}},
          "nbformat": 4, "nbformat_minor": 5}
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    all_kinds = ("reranker", "embedder", "eval", "rerank_data")
    kinds = [a for a in sys.argv[1:] if a in all_kinds] or list(all_kinds)
    for k in kinds:
        if k == "eval":
            write(build_eval(), HERE / "eval_thin.ipynb")
        elif k == "rerank_data":
            write(build_rerank_data(), HERE / "rerank_data.ipynb")
        else:
            write(build(k), HERE / f"train_{k}_thin.ipynb")
