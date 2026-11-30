"""Builds the reranker evaluation notebooks: `rbc eval-rerank` on a rented GPU.

    python notebooks/build_eval_reranker_notebook.py           # -> eval_reranker.ipynb (Colab + Drive)
    python notebooks/build_eval_reranker_notebook.py runpod    # -> eval_reranker_runpod.ipynb (RunPod volume)

The notebooks run the project's own evaluation code (``evaluate_rerank`` / ``blend``) from a
small bundle (zip of the code + the files the evaluation reads), so their results are the
same files ``rbc eval-rerank`` writes locally: copy them back into artifacts/eval/ and
``eval-compare`` / ``eval-blend`` work on them. Shortlists come from a saved
``eval-retrieval --translated`` run, so no LanceDB index or embedding model is needed.

Platform switch, written as R(colab, runpod): where the bundle and results live (Google
Drive / the pod's network volume) and where the Hugging Face token comes from (Colab
Secrets / the pod's environment or the config cell). Edit this file, not the .ipynb files.
"""

import json
import sys
import textwrap
from pathlib import Path

ARGS = [a for a in sys.argv[1:] if not a.endswith(".ipynb")]
if any(a not in ("colab", "runpod") for a in ARGS):
    raise SystemExit("usage: build_eval_reranker_notebook.py [colab|runpod] [out.ipynb]")
RUNPOD = "runpod" in ARGS
NB_NAME = "eval_reranker" + ("_runpod" if RUNPOD else "") + ".ipynb"
CELLS: list[tuple[str, str]] = []


def R(colab: str, runpod: str) -> str:
    """The Colab or the RunPod version of a piece of cell source."""
    return runpod if RUNPOD else colab


def md(s: str) -> None:
    CELLS.append(("markdown", textwrap.dedent(s).strip("\n")))


def code(s: str) -> None:
    CELLS.append(("code", textwrap.dedent(s).strip("\n")))


md(r'''
# Reranker evaluation on Shopify test (''' + R("Colab", "RunPod") + r''' GPU)

Runs `rbc eval-rerank` here instead of on the laptop: the embedder's saved top-20 per test
title is reordered by a (fine-tuned) Qwen3 reranker and scored with the project's own metrics
(acc@k, MRR, hierarchy relations of the top-1), next to the embedding-only order on the same
rows. Several alphas (`alpha * P(yes) + (1 - alpha) * cosine`) come from one reranker pass,
and section 5 sweeps more blends without the model.

**Bundle.** One zip with the project code and the files the evaluation reads (about 32 MB).
Make it on the laptop from the project root:

```bash
zip -r rerank_eval_bundle.zip src/retrieval_based_classification configs \
  data/raw/google_product_taxonomy.txt \
  data/processed/shopify_test_gpc.csv data/processed/shopify_train_gpc.csv \
  data/processed/translations/titles_en.jsonl \
  artifacts/eval/qwen3-embedding-0.6B-1024D-full-llm-en-masking-v1-en/shopify_test \
  -x '*__pycache__*' '*.DS_Store'
```

''' + R(r"""and upload `rerank_eval_bundle.zip` to `MyDrive/retrieval-based-classification/` (no need to
unzip it; section 3 does).""", r"""and put `rerank_eval_bundle.zip` on the pod's network volume, at `/workspace/` (drag it into
Jupyter's file browser, or `runpodctl send rerank_eval_bundle.zip` on the laptop and
`runpodctl receive <code>` in a pod terminal inside `/workspace`). No need to unzip it;
section 3 does.""") + r''' The `artifacts/eval/...-en/shopify_test` folder is the saved
`eval-retrieval --translated` run of the encoder in `encoder_config` (its top 20 are the
shortlists); bundle that encoder's run if you change it.

**Results** go to ''' + R("`MyDrive/retrieval-based-classification/artifacts/eval/<table>-en-rerank-.../shopify_test/`",
                          "`/workspace/rbc-eval/artifacts/eval/<table>-en-rerank-.../shopify_test/` on the volume") + r'''
(`metrics.json`, `predictions.jsonl`). Copy those folders into the project's `artifacts/eval/`
to use `rbc eval-compare` / `rbc eval-blend` locally.

''' + R(r"""**Runtime.** Any GPU runtime. A T4 works but has no bf16, so it runs fp32 (hours for the
full set; `dtype="fp16"` is much faster). The full test set is 9,587 titles x 20 candidates =
~192k pairs: roughly 10-20 min on an L4/A100/H100 in bf16. The models are private: set
`HF_TOKEN` in Colab Secrets (key icon).

**Sections:** 0 install · 1 config · 2 Drive + token · 3 unpack · 4 rerank · 5 blend sweep · 6 save to Drive""",
r"""**Pod.** A GPU pod from a PyTorch template with the network volume attached. An L4 / A40 /
L40S / A100 / H100 runs bf16: the full test set (9,587 titles x 20 candidates = ~192k pairs)
takes roughly 10-20 min. Open Jupyter, upload this notebook anywhere and Run All. The models
are private: add a RunPod secret `HF_TOKEN` and set the pod's environment variable `HF_TOKEN`
to `{{ RUNPOD_SECRET_HF_TOKEN }}`, or paste a token into `HF_TOKEN` in the config cell (kept
out of `CFG`, never saved). Model downloads are cached on the volume, so another pod doesn't
fetch them again. Stop the pod when done: the results stay on the volume.

**Sections:** 0 install · 1 config · 2 Hugging Face token · 3 unpack · 4 rerank · 5 blend sweep · 6 save to the volume""") + r'''
''')

md("## 0. Install\nOnly what's missing; `transformers` is upgraded if older than 5. Restart the kernel and Run All if it says so.")

code(r'''
import subprocess, sys
from importlib.metadata import PackageNotFoundError, version

PINS = {"transformers": "5.23.0", "polars": "2.1.0", "pyarrow": "26.0.1", "pyyaml": "6.0.3", "typer": "0.29.1",
        "tqdm": "4.70.1", "huggingface-hub": "2.4.0"}

def installed(pkg):
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None

need = [f"{p}=={v}" for p, v in PINS.items()
        if installed(p) is None or (p == "transformers" and int(installed(p).split(".")[0]) < 5)]
if need:
    print("installing:", " ".join(need))
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *need])
    stale = [p.split("==")[0] for p in need if p.split("==")[0].replace("-", "_") in sys.modules]
    print(f"{stale} were already imported: restart the kernel, then Run All" if stale else "done")
else:
    print("all present:", ", ".join(f"{p} {installed(p)}" for p in PINS))
''')

md("## 1. Config\nThe only cell to edit.")

code(R(r'''
CFG = dict(
    drive_dir="retrieval-based-classification",   # folder in MyDrive with the bundle ("" = MyDrive itself); results go here
    bundle="rerank_eval_bundle.zip",
''', r'''
import os

VOLUME = "/workspace"   # where the pod's network volume is mounted
HF_TOKEN = os.environ.get("HF_TOKEN", "")   # RunPod secret via the pod env, or paste a token here (kept out of CFG)
os.environ.setdefault("HF_HOME", f"{VOLUME}/.cache/huggingface")   # model downloads survive pod restarts

CFG = dict(
    bundle=f"{VOLUME}/rerank_eval_bundle.zip",
    results_dir=f"{VOLUME}/rbc-eval",   # results go to <results_dir>/artifacts/eval/...
''') + r'''
    # Shortlists: the encoder whose saved eval-retrieval run (<table>-en with translated=True) is bundled
    encoder_config="configs/encoder_full_en_masking_v1.yaml",
    translated=True,               # English titles (the fine-tuned rerankers were trained on them)

    # One evaluation per reranker config (the reranker runs once per config, for all alphas).
    # Add "configs/reranker.yaml" for the untrained Qwen3-Reranker-0.6B baseline.
    reranker_configs=["configs/reranker_lora_en_v1.yaml"],

    dataset="shopify_test",
    k=20,                          # shortlist depth (the saved run has 20)
    alphas=[1.0, 0.7, 0.5, 0.3],   # final = alpha * P(yes) + (1 - alpha) * cosine
    limit=None,                    # e.g. 1000 = same seeded sample as `--limit 1000` locally; None = all 9,587
    seed=0,

    dtype="auto",                  # "auto": bf16 on a GPU that supports it, else fp32 | "fp32" | "bf16" | "fp16"
    batch_size=''' + R("64,                 # pairs per forward pass (256 on a 40-80 GB GPU)",
                     "256,                # pairs per forward pass (lower it on a GPU under 24 GB)") + r'''
    blend_alphas=[round(i / 10, 1) for i in range(11)],   # section 5 sweep
)
CFG
''')

if not RUNPOD:
    md("## 2. Drive and Hugging Face token\nMounts Drive and reads `HF_TOKEN` from Colab Secrets (needed for the private reranker repos).")

    code(r'''
    import os
    from pathlib import Path

    from google.colab import drive

    drive.mount("/content/drive")
    STORE = Path("/content/drive/MyDrive") / CFG["drive_dir"]   # bundle in, results out
    BUNDLE = STORE / CFG["bundle"]
    print(f"Drive folder: {STORE}")

    if not os.environ.get("HF_TOKEN"):
        try:
            from google.colab import userdata
            os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
        except Exception:
            print("no HF_TOKEN in Colab Secrets: private models (swu612/...) will fail to download")
    if os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi
        try:
            print(f"Hugging Face: logged in as {HfApi().whoami()['name']}")
        except Exception as e:
            print(f"Hugging Face token rejected ({type(e).__name__})")
    ''')
else:
    md("## 2. Hugging Face token\nExports the token from the config cell (or the pod's environment) and checks it; the reranker repos are private.")

    code(r'''
    from pathlib import Path

    STORE = Path(CFG["results_dir"])   # results out
    BUNDLE = Path(CFG["bundle"])
    if HF_TOKEN:
        os.environ["HF_TOKEN"] = HF_TOKEN
        from huggingface_hub import HfApi
        try:
            print(f"Hugging Face: logged in as {HfApi().whoami()['name']}")
        except Exception as e:
            print(f"Hugging Face token rejected ({type(e).__name__}): private models (swu612/...) will fail to download")
    else:
        print("no HF_TOKEN: set the pod's HF_TOKEN env var or paste it in the config cell (private models need it)")
    ''')

ROOT_DIR = R("/content/rbc", "/root/rbc")
md(r'''
## 3. Unpack the bundle
Into `''' + ROOT_DIR + r'''` (fast local disk; results are copied to ''' + R("Drive", "the volume") + r''' in section 6).
The project package is imported from there, so its paths (`data/`, `configs/`,
`artifacts/eval/`) point inside `''' + ROOT_DIR + r'''`.
''')

code(r'''
import shutil, zipfile

ROOT = Path("''' + ROOT_DIR + r'''")
if not BUNDLE.exists():
    raise FileNotFoundError(f"{BUNDLE} not found: make it with the zip command at the top and put it there")
if ROOT.exists():
    shutil.rmtree(ROOT)  # always unpack fresh, so a re-uploaded bundle is picked up
with zipfile.ZipFile(BUNDLE) as z:
    z.extractall(ROOT)

sys.path.insert(0, str(ROOT / "src"))
for m in [m for m in sys.modules if m.startswith("retrieval_based_classification")]:
    del sys.modules[m]  # re-running this cell picks up the new code
import retrieval_based_classification.paths as rbc_paths
assert rbc_paths.PROJECT_ROOT == ROOT.resolve(), f"imported the package from {rbc_paths.PROJECT_ROOT}, not {ROOT}"

from retrieval_based_classification.taxonomy_index import load_index_config

INDEX = load_index_config(ROOT / CFG["encoder_config"])
RUN_TABLE = INDEX.table + ("-en" if CFG["translated"] else "")
needed = [
    "data/raw/google_product_taxonomy.txt",
    f"data/processed/{CFG['dataset']}_gpc.csv",
    f"artifacts/eval/{RUN_TABLE}/{CFG['dataset']}/predictions.jsonl",
    f"artifacts/eval/{RUN_TABLE}/{CFG['dataset']}/metrics.json",
    *(["data/processed/translations/titles_en.jsonl"] if CFG["translated"] else []),
    *CFG["reranker_configs"],
]
missing = [p for p in needed if not (ROOT / p).exists()]
if missing:
    raise FileNotFoundError(f"missing from the bundle: {missing}")
if not (ROOT / "data/processed/shopify_train_gpc.csv").exists():
    print("note: no shopify_train_gpc.csv: the seen/unseen-in-train breakdown is skipped")
print(f"unpacked {BUNDLE.name} -> {ROOT}; shortlists from {RUN_TABLE}")
''')

md(r'''
## 4. Rerank and score
For each reranker config: scores every (title, candidate) pair once, then writes one result
per alpha. The printout matches `rbc eval-rerank`: `embedding only` and each `reranked a=...`
row are on the same rows; the recall ceiling is the share of titles whose gold is in the top k
(the reranker can't beat it).
''')

code(r'''
import time
from dataclasses import replace

import torch
from retrieval_based_classification.evaluate import RELATIONS, evaluate_rerank, load_translation_table
from retrieval_based_classification.reranker import RerankerConfig

device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cpu":
    print("WARNING: no GPU found''' + R("; Runtime > Change runtime type > GPU", " (is this a GPU pod?)") + r'''")
else:
    print(f"GPU: {torch.cuda.get_device_name(0)}")
dtype = CFG["dtype"]
if dtype == "auto":
    dtype = "bf16" if device == "cuda" and torch.cuda.is_bf16_supported() else "fp32"

translations = load_translation_table(ROOT / "data/processed/translations") if CFG["translated"] else None
RESULTS = {}  # reranker config -> list of metrics dicts (one per alpha)

for rc_path in CFG["reranker_configs"]:
    rcfg = replace(RerankerConfig.from_yaml(ROOT / rc_path), device=device, dtype=dtype,
                   batch_size=CFG["batch_size"])
    print(f"\n=== {rc_path}: {rcfg.model} ({dtype}, batch {rcfg.batch_size})")
    t0 = time.time()
    results = evaluate_rerank(CFG["dataset"], INDEX, rcfg, CFG["k"], CFG["alphas"],
                              ROOT / "data/raw/google_product_taxonomy.txt", processed_dir=ROOT / "data/processed",
                              out_dir=ROOT / "artifacts/eval", limit=CFG["limit"], seed=CFG["seed"],
                              translations=translations)
    RESULTS[rc_path] = results
    first = results[0]
    print(f"{CFG['dataset']} | {first['embedding_table']} top-{CFG['k']} ({first['shortlist_source']}) -> {rcfg.model}"
          + (f" | sample {CFG['limit']}" if CFG["limit"] else "") + f" | {(time.time() - t0) / 60:.1f} min")
    print(f"  recall ceiling (gold in the top-{CFG['k']}): {first['recall_ceiling']:.3f}")
    emb = first["embedding_overall"]
    keys = [k for k in emb if "@" in k and not k.startswith(("hier_precision", "hier_recall"))]
    print(f"  {'':<22}" + "".join(f"{k:>14}" for k in keys))
    print(f"  {'embedding only':<22}" + "".join(f"{emb[k]:>14.3f}" for k in keys))
    for m in results:
        print(f"  {'reranked a=' + format(m['alpha'], 'g'):<22}" + "".join(f"{m['overall'][k]:>14.3f}" for k in keys))
    for m in results:
        rel = m["overall"]["top1_relation"]
        print(f"  top-1 vs gold (a={m['alpha']:g}): " + "  ".join(f"{r} {rel[r]:.1%}" for r in RELATIONS))
    for m in results:
        print(f"  -> {m['output_dir']}")
    if device == "cuda":
        torch.cuda.empty_cache()
''')

md(r'''
## 5. Blend sweep (no model)
Re-blends the saved reranker and cosine scores of each alpha-1 run, with and without per-title
min-max scaling (cosine sits in a narrow band, P(yes) spans 0-1). Choosing alpha on the test
rows makes that row optimistic: pick it on a `limit=1000` run, then report the full set at
that fixed alpha.
''')

code(r'''
from retrieval_based_classification.evaluate import blend

for rc_path, results in RESULTS.items():
    base = next((m for m in results if m["alpha"] == 1.0), None)
    if base is None:
        print(f"{rc_path}: add alpha 1.0 to CFG['alphas'] for the sweep")
        continue
    for norm in ("none", "minmax"):
        r = blend(base["table"], CFG["dataset"], CFG["blend_alphas"], norm,
                  ROOT / "data/raw/google_product_taxonomy.txt", ROOT / "artifacts/eval")
        keys = [k for k in next(iter(r["results"].values())) if "@" in k
                and not k.startswith(("hier_precision", "hier_recall"))]
        best = max(r["results"], key=lambda a: r["results"][a]["acc@1"])
        print(f"\n{base['table']} | {r['n']} rows | norm={norm}  (alpha 0 = embedding order, 1 = reranker only)")
        print(f"  {'alpha':<7}" + "".join(f"{k:>14}" for k in keys) + f"{'ancestor':>10}{'descendant':>12}")
        for a, m in r["results"].items():
            rel = m["top1_relation"]
            print(f"  {a:<7g}" + "".join(f"{m[k]:>14.3f}" for k in keys)
                  + f"{rel['ancestor']:>10.1%}{rel['descendant']:>12.1%}" + ("  <- best acc@1" if a == best else ""))
''')

md(r'''
## 6. Save to ''' + R("Drive", "the volume") + r'''
Copies every result folder written above to `''' + R("MyDrive/<drive_dir>/artifacts/eval/", "<results_dir>/artifacts/eval/") + r'''`.
Locally, copy them into the project's `artifacts/eval/` (same folder names); then e.g.
`uv run rbc eval-compare` or `uv run rbc eval-blend --table <folder> --save 0.5`.''' + R("", r"""
To get them off the pod: `cd /workspace/rbc-eval && tar czf results.tgz artifacts` and
download `results.tgz` from Jupyter (or `runpodctl send results.tgz`).""") + r'''
''')

code(r'''
saved = []
for results in RESULTS.values():
    for m in results:
        src = Path(m["output_dir"])                      # .../artifacts/eval/<table>/<dataset>
        dst = STORE / "artifacts/eval" / src.parent.name / src.name
        shutil.copytree(src, dst, dirs_exist_ok=True)
        saved.append(dst)
for d in saved:
    print(d)
''' + R(r'''drive.flush_and_unmount()
print("Drive flushed and unmounted (re-run section 2 to mount it again)")
''', ""))


def build(out: Path) -> None:
    cells = []
    for kind, src in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell |= {"execution_count": None, "outputs": []}
        cells.append(cell)
    nb = {"cells": cells,
          "metadata": {**({} if RUNPOD else {"accelerator": "GPU"}),
                       "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.12"}},
          "nbformat": 4, "nbformat_minor": 5}
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    out_arg = next((a for a in sys.argv[1:] if a.endswith(".ipynb")), None)
    build(Path(out_arg) if out_arg else Path(__file__).resolve().parent / NB_NAME)
