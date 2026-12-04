"""Builds the reranker fine-tuning notebooks from the cell sources below.

    python notebooks/build_reranker_notebook.py                   # -> finetune_reranker.ipynb (Colab, LoRA)
    python notebooks/build_reranker_notebook.py databricks        # -> finetune_reranker_databricks.ipynb
    python notebooks/build_reranker_notebook.py full              # -> finetune_reranker_full.ipynb (Colab, full)
    python notebooks/build_reranker_notebook.py databricks full   # -> finetune_reranker_full_databricks.ipynb
    python notebooks/build_reranker_notebook.py runpod full       # -> finetune_reranker_full_runpod.ipynb

Same layout as the embedder notebooks (build_finetune_notebooks.py): install, config,
resumable checkpoints in two slots, history.jsonl, export, push to the Hub. Two switches:

- method, written as P(lora, full): LoRA adapters (merged at export) or every weight trained
  (best weights saved straight into model/; optimizer state optional in checkpoints).
- platform, written as D(colab, databricks, runpod): storage and the Hugging Face token
  (runpod falls back to the Colab source where it isn't given):

- Colab: data and run folder in Google Drive (or data from hf_data_repo); HF_TOKEN from
  Colab Secrets.
- Databricks: data and run folder in a Unity Catalog Volume (``VOLUME``); the HF token is
  pasted into the config cell, in its own variable so it is never saved or pushed.
- RunPod: data and run folder on the pod's network volume (``VOLUME``, /workspace by
  default), an ordinary filesystem; the HF token from the pod's environment (a RunPod
  secret) or pasted into the config cell, likewise kept out of CFG.

Edit this file, not the .ipynb files, and rebuild both.
"""

import json
import sys
import textwrap
from pathlib import Path

ARGS = [a for a in sys.argv[1:] if not a.endswith(".ipynb")]
if any(a not in ("colab", "databricks", "runpod", "lora", "full") for a in ARGS):
    raise SystemExit("usage: build_reranker_notebook.py [colab|databricks|runpod] [lora|full] [out.ipynb]")
DATABRICKS = "databricks" in ARGS
RUNPOD = "runpod" in ARGS
if DATABRICKS and RUNPOD:
    raise SystemExit("pick one platform")
COLAB = not (DATABRICKS or RUNPOD)
FULL = "full" in ARGS
NB_NAME = ("finetune_reranker" + ("_full" if FULL else "") + ("_databricks" if DATABRICKS else "")
           + ("_runpod" if RUNPOD else "") + ".ipynb")
CELLS: list[tuple[str, str]] = []


def D(colab: str, databricks: str, runpod: str | None = None) -> str:
    """The Colab, Databricks or RunPod version of a piece of cell source (RunPod defaults to Colab's)."""
    if DATABRICKS:
        return databricks
    if RUNPOD and runpod is not None:
        return runpod
    return colab


def P(lora: str, full: str) -> str:
    """The LoRA or the full fine-tuning version of a piece of cell source."""
    return full if FULL else lora


def md(s: str) -> None:
    CELLS.append(("markdown", textwrap.dedent(s).strip("\n")))  # dedent: some cells sit in an if block


def code(s: str) -> None:
    CELLS.append(("code", textwrap.dedent(s).strip("\n")))


md(r'''
# Reranker fine-tuning (''' + P(r"""LoRA""", r"""full""") + r'''): Qwen3-Reranker-0.6B → Google Product Taxonomy

Fine-tunes the cross-encoder that reorders the embedder's top 20. It reads a product title
and one category path together and answers "yes" / "no"; the score is P("yes"), exactly as
the project's `QwenReranker` (`rbc eval-rerank`) computes it, with the same prompt and
instruction. ''' + P(r"""Only LoRA adapters are trained (about 10M of 606M weights); the best adapter is
merged into the base weights at export.""", r"""Every weight is trained (optionally keeping the token-embedding matrix frozen);
the best weights are saved straight into `model/`.

**Memory and storage.** fp32 weights + gradients + AdamW state are about 10 GB of GPU memory
before activations: an L4 / A100 is comfortable, a 16 GB T4 is tight (lower `groups_per_batch`
and raise `grad_accum`). A checkpoint with optimizer state is about 7 GB; two slots plus the
best model come to about 17 GB""" + D(", more than a free 15 GB Drive", "", " (size the network volume for it)") + r""". `save_optimizer=False` writes
weights-only checkpoints (about 2.4 GB each); resuming then restarts AdamW's moments.""") + r'''

**Data.** `rbc rerank-data` groups (one per Shopify-train title, English titles): the gold
plus ~15 negatives mined from the fine-tuned and base embedders' top 30, the gold's
ancestors (exact labels only), the LLM's s/c/x negatives and a random same-branch category.
Categories that may also be correct (the gold's descendants; for cut-back labels also its
ancestors) are never negatives.

**Loss.** Per group, a softmax over the candidates' scores `logit(yes) - logit(no)` with
cross-entropy on the gold (listwise: the reranker's job is to put the gold first among
close candidates), plus a small pointwise yes/no term (`pointwise_weight`) that keeps
P("yes") calibrated for blending with the cosine score (`eval-rerank --alpha`).

**Validation.** Held-out groups (`val_groups.jsonl`, split by title). Every candidate of
each group is scored; acc@1 / MRR are within the group, next to the embedder's own order
of the same candidates. Groups are not the real test shortlists, so the real number comes
from `rbc eval-rerank` on Shopify test after export (section 8 writes the command).
''' + D(r"""
**Files** (paths relative to the project root, which is found automatically):

| file | where it comes from |
|---|---|
| `data/processed/rerank/train_groups.jsonl` | `rbc rerank-data`; upload it, or set `hf_data_repo` to download it |
| `data/processed/rerank/val_groups.jsonl` | the same |

**On Google Colab:** pick a GPU runtime, put the files in a Drive folder (default
`MyDrive/retrieval-based-classification/`, keeping the paths above), and Run All. The run
folder goes to Drive, so checkpoints survive disconnects; re-open and Run All to resume.
Set `HF_TOKEN` in Colab Secrets (key icon) for `push_to_hub` / `hf_data_repo`.

**Sections:** 0 install · 1 config · 1b Colab · 2 setup · 3 data · 4 model & prompt ·
5 validation · 6 train · 7 results · 8 export & push · 9 try it · 10 Colab: flush Drive
""", r"""
**Files**, in a Unity Catalog Volume (set `VOLUME` in the config cell):

| file | where it comes from |
|---|---|
| `<VOLUME>/rerank/train_groups.jsonl` | `rbc rerank-data` (`data/processed/rerank/`), uploaded to the Volume |
| `<VOLUME>/rerank/val_groups.jsonl` | the same |

The run folder (checkpoints, """ + P("best adapter, merged model", "best model") + r""", history) goes to
`<VOLUME>/models/<run_name>/`, so it survives cluster restarts; re-attach and Run All to resume.
Volumes only accept whole files written front to back (no appends, seeks or in-place
overwrites), so every run file is written that way: old file deleted, new one written in one
go; `history.jsonl` is rewritten rather than appended to; optimizer state is serialized in
memory first. Nothing is written to the cluster's local disk.

**On Databricks:** a single-node GPU cluster on an ML runtime (e.g. an A10G or A100 node).
Paste a Hugging Face **write** token into `HF_TOKEN` in the config cell for `push_to_hub`. It
is kept out of `CFG`, so it never lands in a checkpoint, `summary.json` or the Hub repo;
still, clear it before sharing or committing the notebook (a Databricks secret,
`dbutils.secrets.get(...)`, avoids pasting it at all).

**Sections:** 0 install · 1 config · 1b Hugging Face token · 2 setup · 3 data ·
4 model & prompt · 5 validation · 6 train · 7 results · 8 export & push · 9 try it
""", r"""
**Files**, on the pod's network volume (set `VOLUME` in the config cell; RunPod mounts it at
`/workspace`), under the project folder `<VOLUME>/retrieval-based-classification/`:

| file | where it comes from |
|---|---|
| `data/processed/rerank/train_groups.jsonl` | `rbc rerank-data`; upload it, or set `hf_data_repo` to download it |
| `data/processed/rerank/val_groups.jsonl` | the same |

The run folder (checkpoints, """ + P("best adapter, merged model", "best model") + r""", history) goes to
`<VOLUME>/retrieval-based-classification/artifacts/models/<run_name>/` and the Hugging Face
cache to `<VOLUME>/.cache/huggingface`, so both survive the pod being stopped or replaced
(the container disk does not). Re-open the notebook on a pod with the same volume and Run All
to resume.""" + P("", r""" Size the volume for about 20 GB of run files with `save_optimizer=True`
(two 7 GB checkpoints plus the 2.4 GB model), about 10 GB with `False`.""") + r"""

**On RunPod:** a GPU pod (an A40 / L40S / RTX 4090 / A100 is comfortable) from a PyTorch
template, with the network volume attached; open Jupyter, upload this notebook to the project
folder and Run All. For `push_to_hub`, add a RunPod secret `HF_TOKEN` and set the pod's
environment variable `HF_TOKEN` to `{{ RUNPOD_SECRET_HF_TOKEN }}`, or paste a **write** token
into `HF_TOKEN` in the config cell. Either way it is kept out of `CFG`, so it is never saved
or pushed. Stop the pod when the run is done: the volume keeps everything.

**Sections:** 0 install · 1 config · 1b Hugging Face token · 2 setup · 3 data ·
4 model & prompt · 5 validation · 6 train · 7 results · 8 export & push · 9 try it
""") + r'''
''')

md(r"""
## 0. Install
Installs the pinned packages this notebook needs into the running kernel, skipping any that are
already present. An existing `torch` is never replaced, and `transformers` is upgraded only if
older than 5. """ + D(r"""If it says to restart, restart the kernel and Run All.""",
                    r"""If anything was installed, it restarts Python (`dbutils.library.restartPython()`);
then run the notebook again from the top (nothing is reinstalled the second time).""") + r"""
""")

code(r"""
import subprocess, sys
from importlib.metadata import PackageNotFoundError, version

PINS = {
    "torch": "2.15.0",
    "transformers": "5.23.0",
""" + P(r'''    "peft": "0.22.0",
''', "") + r"""    "safetensors": "0.8.0",
    "huggingface-hub": "2.4.0",
    "numpy": "2.5.5",
    "pyyaml": "6.0.3",
    "tqdm": "4.70.1",
    "matplotlib": "3.11.2",
    "ipywidgets": "8.1.9",
}

def installed(pkg):
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None

need = []
for pkg, pin in PINS.items():
    have = installed(pkg)
    if have is None or (pkg == "transformers" and int(have.split(".")[0]) < 5):
        need.append(f"{pkg}=={pin}")

if need:
    print("installing:", " ".join(need))
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *need])
""" + D(r'''    stale = [p.split("==")[0] for p in need if p.split("==")[0].replace("-", "_") in sys.modules]
    if stale:
        print(f"{stale} were already imported: restart the kernel, then Run All again")
    else:
        print("done")''', r'''    # The runtime preloads some of these; restart so every cell sees the new versions.
    print("installed; restarting Python. Run the notebook again from the top.")
    dbutils.library.restartPython()  # Databricks builtin''') + r"""
else:
    print("all packages present:", ", ".join(f"{p} {installed(p)}" for p in PINS))
""")

md("## 1. Config\nThe only cell to edit between runs. Give every run its own `run_name`.")

code(r'''
import json, os
''' + D(r"""""", r"""
VOLUME = "/Volumes/<catalog>/<schema>/<volume>"  # Unity Catalog Volume with rerank/{train,val}_groups.jsonl
HF_TOKEN = ""  # Hugging Face *write* token for push_to_hub. Kept out of CFG: never saved, logged or pushed.
               # Clear it before sharing/committing, or use HF_TOKEN = dbutils.secrets.get("<scope>", "<key>")
""", r"""
VOLUME = "/workspace"  # where the pod's network volume is mounted
HF_TOKEN = os.environ.get("HF_TOKEN", "")  # RunPod secret via the pod env, or paste a *write* token here.
                                           # Kept out of CFG: never saved, logged or pushed.
os.environ.setdefault("HF_HOME", f"{VOLUME}/.cache/huggingface")  # model downloads survive pod restarts
""") + r'''
CFG = dict(
    run_name="rerank-lora-en-v1",

    # Model and prompt: same as configs/reranker.yaml, so the result drops into `rbc eval-rerank`.
    base_model="Qwen/Qwen3-Reranker-0.6B",
    instruction=("Given an e-commerce product title, judge whether the Google Product Taxonomy category is the "
                 "most specific correct category for the product"),
    max_length=512,               # tokens per pair, prompt included (pairs are ~100-150)

''' + P(r"""    # LoRA
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    lora_targets=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
""", r"""    # Full fine-tuning: every weight trains. fp32 weights + gradients + AdamW state are about
    # 10 GB of GPU memory before activations (an L4 / A100 is comfortable; a 16 GB T4 is tight).
    freeze_embeddings=False,      # True = keep the 151k x 1024 token-embedding matrix (~155M params) frozen
    save_optimizer=True,          # False = weights-only checkpoints (~2.4 GB, not ~7 GB); resume restarts AdamW moments
""") + r'''
    # Groups
    group_size=16,                # gold + up to 15 negatives per title (sampled if a group has more)
    sources=None,                 # keep only these negative sources, e.g. ["retriever", "ancestor"]; None = all
                                  # (retriever, ancestor, llm_s, llm_c, llm_x, easy, fill)
    title_field="title_en",       # "title_en" (English) | "title" (original)

    # Loss
    pointwise_weight=0.1,         # weight of the yes/no BCE term next to the listwise loss (0 = listwise only)
    listwise_temperature=1.0,     # softmax temperature over a group's scores

    # Optimisation
    epochs=1,
    groups_per_batch=4,           # groups per forward pass (x group_size pairs)
    grad_accum=2,                 # forward passes per optimizer step (effective 8 groups = 128 pairs)
    lr=''' + P("1e-4", "2e-5") + r''',
    weight_decay=0.01,
    warmup_ratio=0.05,
    grad_clip=1.0,
    grad_checkpointing=True,
    precision="auto",             # "auto": bf16 autocast on CUDA, fp32 elsewhere | "fp32" | "bf16"

    # Validation, checkpoints, logging
    val_limit=600,                # validation groups scored per eval (None = all ~1.8k)
    select_metric="acc@1",        # keep the best ''' + P("adapter", "weights") + r''' by this validation metric
    eval_every=300,               # optimizer steps
    save_every=300,               # optimizer steps
    log_every=10,                 # optimizer steps
    early_stop_patience=None,     # stop after N evals without improvement (None = never)
    eval_batch_size=64,           # pairs per forward pass when scoring
    seed=0,
    limit=None,                   # use only this many training groups (smoke tests)

''' + D(r"""    # Data
    train_file="data/processed/rerank/train_groups.jsonl",
    val_file="data/processed/rerank/val_groups.jsonl",
    hf_data_repo=None,            # e.g. "swu612/retrieval-based-classification": download the groups if missing
    hf_train_path="rerank/train_groups.jsonl",
    hf_val_path="rerank/val_groups.jsonl",

    # Output
    out_dir="artifacts/models",
    push_to_hub="swu612/rbc-qwen3-reranker-lora-en-v1",  # private Hub repo for the best model; None = don't push
    root=None,                    # project root; None = find it from the working directory

    # Google Colab: mount Drive and keep the run folder (checkpoints, adapters, model) there
    use_drive="auto",             # "auto" = only on Colab | True | False
    drive_dir="retrieval-based-classification",  # folder inside MyDrive; the data files can live here too
)""", r"""    # Data (Unity Catalog Volume)
    train_file=f"{VOLUME}/rerank/train_groups.jsonl",
    val_file=f"{VOLUME}/rerank/val_groups.jsonl",

    # Output: the run folder is <out_dir>/<run_name> (checkpoints, adapters, merged model, history)
    out_dir=f"{VOLUME}/models",
    push_to_hub="swu612/rbc-qwen3-reranker-lora-en-v1",  # private Hub repo for the best model; None = don't push
)""", r"""    # Data (paths relative to root)
    train_file="data/processed/rerank/train_groups.jsonl",
    val_file="data/processed/rerank/val_groups.jsonl",
    hf_data_repo="swu612/retrieval-based-classification",  # download the groups if missing (None = upload them yourself)
    hf_train_path="rerank/train_groups.jsonl",
    hf_val_path="rerank/val_groups.jsonl",

    # Output: the run folder is <root>/<out_dir>/<run_name> (checkpoints, adapters, merged model, history)
    out_dir="artifacts/models",
    push_to_hub="swu612/rbc-qwen3-reranker-lora-en-v1",  # private Hub repo for the best model; None = don't push
    root=f"{VOLUME}/retrieval-based-classification",  # project folder on the network volume
)""") + r'''

# For headless runs: FT_CFG_OVERRIDES='{"run_name": "x", "epochs": 1}' overrides any key.
CFG.update(json.loads(os.environ.get("FT_CFG_OVERRIDES", "{}")))
CFG
''')

if COLAB:
    md(r'''
    ## 1b. Colab (skipped elsewhere)
    Mounts Google Drive and picks up `HF_TOKEN` from Colab Secrets (key icon in the left sidebar)
    for the data download and `push_to_hub`.
    ''')

    code(r'''
    import importlib.util
    from pathlib import Path

    IN_COLAB = importlib.util.find_spec("google.colab") is not None
    USE_DRIVE = IN_COLAB if CFG["use_drive"] == "auto" else bool(CFG["use_drive"])
    DRIVE_ROOT = None

    if USE_DRIVE:
        if not IN_COLAB:
            raise RuntimeError("use_drive needs Google Colab; set use_drive='auto' or False here")
        from google.colab import drive
        drive.mount("/content/drive")
        DRIVE_ROOT = Path("/content/drive/MyDrive") / CFG["drive_dir"]
        DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
        print(f"Drive folder: {DRIVE_ROOT}")

    if IN_COLAB:
        if not os.environ.get("HF_TOKEN"):
            try:
                from google.colab import userdata
                os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
                print("HF_TOKEN loaded from Colab Secrets")
            except Exception:
                print("no HF_TOKEN in Colab Secrets (needed for push_to_hub / hf_data_repo)")
    else:
        print("not on Colab: nothing to do")
    ''')
else:
    md(r"""
## 1b. Hugging Face token
Exports the token from the config cell""" + D("", "", " (or the pod's environment)") + r""" for `push_to_hub` and checks it. The token never goes
into `CFG`, so it isn't saved with checkpoints or uploaded.
""")

    code(r"""
from pathlib import Path

DRIVE_ROOT = None  # Colab-only; defined so the shared cells run unchanged
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
    from huggingface_hub import HfApi
    try:
        print(f"Hugging Face: logged in as {HfApi().whoami()['name']}")
    except Exception as e:
        print(f"Hugging Face token rejected ({type(e).__name__}); fix HF_TOKEN before the push in section 8")
elif CFG["push_to_hub"]:
    print("no HF_TOKEN: """ + D("", "", "set the pod's HF_TOKEN env var or ") + r"""paste it in the config cell, "
          "or set push_to_hub=None (the push in section 8 would fail)")
""")


md("## 2. Setup")

code(r'''
import math, random, shutil, time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
''' + P(r"""from peft import LoraConfig, PeftModel, get_peft_model
""", "") + r'''from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


''' + D(r'''def find_root() -> Path:
    """Where the data files are: ``root`` if set, else the Drive folder (Colab), else the
    working directory or one of its parents."""
    if CFG["root"]:
        return Path(CFG["root"]).resolve()
    here = Path.cwd().resolve()
    candidates = ([DRIVE_ROOT] if DRIVE_ROOT else []) + [here, *here.parents]
    for d in candidates:
        if (d / CFG["train_file"]).exists():
            return d
    for d in candidates:
        if (d / "requirements-finetune.txt").exists() or (d / "pyproject.toml").exists():
            return d
    return DRIVE_ROOT or here


ROOT = find_root()
OUT_ROOT = DRIVE_ROOT or ROOT              # outputs go to Drive on Colab
RUN_DIR = OUT_ROOT / CFG["out_dir"] / CFG["run_name"]''', r'''ROOT = Path(CFG["train_file"]).parent     # the Volume folder with the groups
OUT_ROOT = Path(CFG["out_dir"])
RUN_DIR = OUT_ROOT / CFG["run_name"]       # on the Volume: survives cluster restarts''') + r'''
# Two checkpoint slots, written alternately and overwritten in place (never deleted, so a
# Drive mount doesn't fill its trash); checkpoint.json names the latest complete one.
CKPT_SLOTS = {"a": RUN_DIR / "checkpoint-a", "b": RUN_DIR / "checkpoint-b"}
CKPT_POINTER = RUN_DIR / "checkpoint.json"
''' + P(r"""BEST_DIR = RUN_DIR / "best_adapter"        # best LoRA adapter by validation metric
MODEL_DIR = RUN_DIR / "model"              # merged final model
RUN_CFG = "config.json"                    # run settings, saved in each checkpoint
""", r"""MODEL_DIR = RUN_DIR / "model"              # final model = best weights by validation metric
BEST_DIR = MODEL_DIR                       # best weights are saved straight into model/ (no extra 2.4 GB copy)
RUN_CFG = "run_config.json"                # run settings; "config.json" is the model's own file here
""") + r'''HISTORY = RUN_DIR / "history.jsonl"
RUN_DIR.mkdir(parents=True, exist_ok=True)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

if CFG["precision"] == "bf16" or (CFG["precision"] == "auto" and DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()):
    AMP_DTYPE = torch.bfloat16
else:
    AMP_DTYPE = None

# P(yes) must agree this closely in the match checks (bf16 adds a little rounding noise).
MATCH_MAX_DIFF = 0.02 if AMP_DTYPE else 1e-3


def autocast():
    """bf16 autocast for the forward pass on GPU; weights (incl. LoRA) stay fp32."""
    return torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE) if AMP_DTYPE else nullcontext()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


seed_everything(CFG["seed"])
print(f"data:   {ROOT}")
print(f"run:    {RUN_DIR}" + ("  (Google Drive)" if DRIVE_ROOT else ""))  # DRIVE_ROOT is None on Databricks
print(f"device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)}, "
      f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB)" if DEVICE.type == "cuda" else ""))
print(f"precision: {'bf16 autocast' if AMP_DTYPE else 'fp32'}")
''' + P(r"""import peft, transformers
print(f"torch {torch.__version__} | transformers {transformers.__version__} | peft {peft.__version__}")""",
        r"""import transformers
print(f"torch {torch.__version__} | transformers {transformers.__version__}")""") + r'''


# --- Writing run files ---------------------------------------------------------------------
''' + D(r'''# A normal filesystem (Google Drive, a RunPod volume): files are overwritten in place
# (deleting them would fill Drive's trash with every checkpoint).
def write_file(path: Path, data: bytes | str) -> None:
    """Write a whole file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        path.write_bytes(data)
    else:
        path.write_text(data, encoding="utf-8")


def clear_dir(d: Path) -> None:
    """Before save_pretrained into ``d``: nothing to do here (it overwrites in place)."""
    d.mkdir(parents=True, exist_ok=True)


def replace_file(tmp: Path, dst: Path) -> None:
    os.replace(tmp, dst)''', r'''# Unity Catalog Volumes only take whole files written front to back: no appends, no seeks,
# and not always an overwrite in place. So every write here deletes the old file first and
# writes the new one in one go; history.jsonl is rewritten whole instead of appended to, and
# torch.save goes to memory first.
def write_file(path: Path, data: bytes | str) -> None:
    """Write a whole file onto the Volume (delete, then write front to back)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    with path.open("wb") as f:
        f.write(data if isinstance(data, bytes) else data.encode("utf-8"))


def clear_dir(d: Path) -> None:
    """Before save_pretrained into ``d``: delete the files it would overwrite."""
    d.mkdir(parents=True, exist_ok=True)
    for f in d.rglob("*"):
        if f.is_file():
            f.unlink()


def replace_file(tmp: Path, dst: Path) -> None:
    """Rename ``tmp`` onto ``dst``; if the Volume won't rename onto an existing file, delete it first."""
    try:
        os.replace(tmp, dst)
    except OSError:
        dst.unlink(missing_ok=True)
        os.replace(tmp, dst)''') + r'''


def torch_bytes(obj) -> bytes:
    """torch.save into memory (its zip writer may seek), so the file is written in one go."""
    import io
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()
''')

md(r'''
## 3. Data
Loads the groups''' + D(r""" (downloading them from `hf_data_repo` if they aren't on disk)""",
                         r""" from the Volume""") + r''', keeps the
chosen negative sources, and fixes each epoch's group order with the seed. A group with more
than `group_size - 1` negatives gets a seeded sample of them each epoch.
''')

code(r'''
''' + D(r'''def fetch(rel: str, hf_path: str) -> Path:
    path = ROOT / rel
    if not path.exists():
        if not CFG["hf_data_repo"]:
            raise FileNotFoundError(f"{path} not found; run `rbc rerank-data` and upload it, or set hf_data_repo")
        from huggingface_hub import hf_hub_download
        cached = hf_hub_download(CFG["hf_data_repo"], hf_path, repo_type="dataset")
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, path)
        print(f"downloaded {CFG['hf_data_repo']}/{hf_path}")
    return path''', r'''def fetch(file: str) -> Path:
    path = Path(file)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; upload data/processed/rerank/*.jsonl (`rbc rerank-data`) "
                                f"to the Volume under rerank/, or fix VOLUME in the config cell")
    return path''') + r'''


def load_groups(path: Path) -> tuple[list[dict], Counter]:
    groups, dropped = [], Counter()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            g = json.loads(line)
            title = (g.get(CFG["title_field"]) or "").strip()
            negs = [n for n in g["negatives"] if CFG["sources"] is None or n["source"] in CFG["sources"]]
            if not title:
                dropped["empty_title"] += 1
            elif not negs:
                dropped["no_negatives"] += 1
            else:
                groups.append({"title": title, "gold_id": g["gold_id"], "gold_path": g["gold_path"],
                               "gold_rank": g.get("gold_rank") or {}, "negatives": negs})
    return groups, dropped


''' + D(r'''train_groups, d_tr = load_groups(fetch(CFG["train_file"], CFG["hf_train_path"]))
val_groups, d_va = load_groups(fetch(CFG["val_file"], CFG["hf_val_path"]))''', r'''train_groups, d_tr = load_groups(fetch(CFG["train_file"]))
val_groups, d_va = load_groups(fetch(CFG["val_file"]))''') + r'''
if CFG["limit"]:
    train_groups = train_groups[: CFG["limit"]]
if CFG["val_limit"]:
    val_groups = val_groups[: CFG["val_limit"]]

MINERS = list(train_groups[0]["gold_rank"]) if train_groups else []


def short(miner: str) -> str:
    """Metric suffix for a miner table, e.g. ...-full-llm-en-masking-v1 -> full-llm-en-masking-v1."""
    return miner.split("1024D-")[-1]
src = Counter(n["source"] for g in train_groups for n in g["negatives"])
print(f"{len(train_groups):,} train groups (dropped {dict(d_tr) or 'none'}), "
      f"{len(val_groups):,} validation groups (dropped {dict(d_va) or 'none'})")
print(f"negatives per train group: mean {np.mean([len(g['negatives']) for g in train_groups]):.1f}; "
      f"sources {dict(src.most_common())}")
print(f"miners (validation baselines emb_acc@1_<miner>): {[short(m) for m in MINERS]}")


def group_pairs(g: dict, rng: random.Random | None) -> tuple[list[str], list[int]]:
    """Candidate paths (gold first) and their ids; ``rng`` samples negatives (training),
    None keeps them all (validation)."""
    negs = g["negatives"]
    room = CFG["group_size"] - 1
    if rng is not None and len(negs) > room:
        negs = rng.sample(negs, room)
    return [g["gold_path"]] + [n["path"] for n in negs], [g["gold_id"]] + [n["id"] for n in negs]


def epoch_batches(epoch: int) -> list[list[int]]:
    """Group indices per forward pass for one epoch (same seed -> same batches, for resuming)."""
    order = list(range(len(train_groups)))
    random.Random(CFG["seed"] * 1000 + epoch).shuffle(order)
    n = CFG["groups_per_batch"]
    return [order[s : s + n] for s in range(0, len(order), n)]


_g = train_groups[0]
print(f"\nexample: {_g['title']!r}\n  gold: {_g['gold_path']}")
for n in _g["negatives"][:6]:
    print(f"  neg [{n['source']}]: {n['path']}")
''')

md(r'''
## 4. Model and prompt
The prompt and score mirror the project's `QwenReranker` exactly: system prefix +
`<Instruct>/<Query>/<Document>` + the assistant suffix with an empty think block, left
padding, and the yes/no logits at the last position. Training uses the score
`s = logit(yes) - logit(no)`; P("yes") = sigmoid(s) is what `eval-rerank` reports. Only the
two needed rows of the LM head are computed, not the full 151k-token vocabulary.
''')

code(r'''
SYSTEM_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
    'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
ASSISTANT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

tokenizer = AutoTokenizer.from_pretrained(CFG["base_model"], padding_side="left")
PREFIX_IDS = tokenizer.encode(SYSTEM_PREFIX, add_special_tokens=False)
SUFFIX_IDS = tokenizer.encode(ASSISTANT_SUFFIX, add_special_tokens=False)
YES_ID = tokenizer.convert_tokens_to_ids("yes")
NO_ID = tokenizer.convert_tokens_to_ids("no")


def format_pair(query: str, document: str) -> str:
    return f"<Instruct>: {CFG['instruction']}\n<Query>: {query}\n<Document>: {document}"


def tokenize_pairs(queries: list[str], documents: list[str]) -> dict:
    # Same as reranker.py:QwenReranker._batch.
    room = CFG["max_length"] - len(PREFIX_IDS) - len(SUFFIX_IDS)
    enc = tokenizer([format_pair(q, d) for q, d in zip(queries, documents)], padding=False,
                    truncation="longest_first", max_length=room, add_special_tokens=False,
                    return_attention_mask=False)
    ids = [PREFIX_IDS + x + SUFFIX_IDS for x in enc["input_ids"]]
    batch = tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt")
    return {k: v.to(DEVICE) for k, v in batch.items()}


def parts(m):
    """(transformer body, lm_head) of a plain or LoRA-wrapped causal LM."""
    base = m.get_base_model() if hasattr(m, "get_base_model") else m
    return base.model, base.lm_head


def pair_scores(m, queries: list[str], documents: list[str]) -> torch.Tensor:
    """logit(yes) - logit(no) at the last position, one per pair (fp32)."""
    body, head = parts(m)
    batch = tokenize_pairs(queries, documents)
    with autocast():
        hidden = body(**batch, use_cache=False).last_hidden_state[:, -1, :]
    w = head.weight[[NO_ID, YES_ID]].float()
    logits = hidden.float() @ w.T
    if getattr(head, "bias", None) is not None:
        logits = logits + head.bias[[NO_ID, YES_ID]].float()
    return logits[:, 1] - logits[:, 0]


@torch.no_grad()
def score(m, queries: list[str], documents: list[str], batch_size: int | None = None) -> np.ndarray:
    """Inference scores s (not P(yes)) for many pairs, batched by length."""
    was_training = m.training
    m.eval()
    bs = batch_size or CFG["eval_batch_size"]
    order = sorted(range(len(queries)), key=lambda i: -len(queries[i]) - len(documents[i]))
    out = np.empty(len(queries), dtype=np.float32)
    for s in range(0, len(order), bs):
        idx = order[s : s + bs]
        out[idx] = pair_scores(m, [queries[i] for i in idx], [documents[i] for i in idx]).cpu().numpy()
    if was_training:
        m.train()
    return out


def load_base():
    return AutoModelForCausalLM.from_pretrained(CFG["base_model"], dtype=torch.float32)


''' + P(r"""model = get_peft_model(
    load_base(),
    LoraConfig(r=CFG["lora_r"], lora_alpha=CFG["lora_alpha"], lora_dropout=CFG["lora_dropout"],
               target_modules=CFG["lora_targets"], bias="none", task_type="CAUSAL_LM"),
).to(DEVICE)
""", r"""model = load_base().to(DEVICE)
if CFG["freeze_embeddings"]:
    model.get_input_embeddings().weight.requires_grad_(False)
""") + r'''if CFG["grad_checkpointing"]:
    if hasattr(model, "activation_checkpointing_enable"):  # transformers >= 5 name
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
''' + P(r"""    model.enable_input_require_grads()
model.print_trainable_parameters()""", r"""    if CFG["freeze_embeddings"]:
        model.enable_input_require_grads()
_n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
_n_all = sum(p.numel() for p in model.parameters())
print(f"trainable params: {_n_train / 1e6:.0f}M of {_n_all / 1e6:.0f}M ({_n_train / _n_all:.0%})")""") + r'''
''')

md(r'''
**Match check against the project reranker.** If the project package is installed (e.g. this
notebook runs inside the repo), score a few pairs with `QwenReranker` and with this notebook's
code (''' + P("LoRA starts as a no-op", "before any training step") + r'''), and require the same P("yes"). Skipped otherwise.
''')

code(r'''
_q = ["Orthopedic Memory Foam Dog Bed", "usb-c charging cable 2m", "Orthopedic Memory Foam Dog Bed"]
_d = ["Animals & Pet Supplies > Pet Supplies > Dog Supplies > Dog Beds", "Electronics > Electronics Accessories > Cables",
      "Home & Garden > Kitchen & Dining"]
try:
    from retrieval_based_classification.reranker import QwenReranker, RerankerConfig
except ImportError:
    print("skipped: project package not installed (this notebook mirrors reranker.py)")
else:
    _ref = QwenReranker(RerankerConfig(model=CFG["base_model"], instruction=CFG["instruction"],
                                       max_length=CFG["max_length"], device="cpu"))
    a = _ref.score(_q, _d)
    with ''' + P("model.disable_adapter()", "nullcontext()") + r''':
        b = 1 / (1 + np.exp(-score(model, _q, _d)))
    print(f"P(yes) project: {np.round(a, 4)}  notebook: {np.round(b, 4)}")
    assert np.abs(a - b).max() < MATCH_MAX_DIFF, "training and inference scores differ"
    del _ref
''')

md(r'''
## 5. Validation
Scores every candidate of each validation group. **acc@1** = the gold scores highest in its
group; **mrr** over the group; **emb_acc@1_<miner>** = the same, ordering the candidates by
that embedder's rank instead (candidates outside its top 30 last). The fine-tuned embedder
saw these titles in training, so its number is inflated; the base model's is the fair one. **top1_ancestor** = the top candidate is the gold's ancestor (too
broad); **p_yes_gold / p_yes_neg** = mean P("yes") (calibration).
''')

code(r'''
def is_ancestor(a: str, b: str) -> bool:
    """Path ``a`` is a strict ancestor of path ``b``."""
    return b.startswith(a + " > ")


@torch.no_grad()
def validate(m) -> dict:
    qs, ds, spans = [], [], []
    for g in val_groups:
        docs, _ = group_pairs(g, None)
        spans.append((len(ds), len(docs)))
        qs += [g["title"]] * len(docs)
        ds += docs
    s = score(m, qs, ds)
    n = len(val_groups)
    acc = rr = anc = 0.0
    emb_acc = Counter()
    p_gold, p_neg = [], []
    errors = Counter()
    for g, (start, size) in zip(val_groups, spans):
        sc = s[start : start + size]
        rank = 1 + int((sc[1:] > sc[0]).sum())
        acc += rank == 1
        rr += 1 / rank
        top = int(sc.argmax())
        if top != 0:
            neg = g["negatives"][top - 1] if top - 1 < len(g["negatives"]) else None
            anc += bool(neg) and is_ancestor(neg["path"], g["gold_path"])
            errors[neg["source"] if neg else "?"] += 1
        for miner in MINERS:
            def r_(x):
                v = x.get(miner) if isinstance(x, dict) else None
                return v if v is not None else 10**6
            emb_acc[miner] += all(r_(g["gold_rank"]) < r_(nn["rank"]) for nn in g["negatives"][: size - 1])
        p = 1 / (1 + np.exp(-sc))
        p_gold.append(p[0])
        p_neg.extend(p[1:])
    out = {"acc@1": acc / n, "mrr": rr / n, "top1_ancestor": anc / n,
           "p_yes_gold": float(np.mean(p_gold)), "p_yes_neg": float(np.mean(p_neg))}
    out |= {f"emb_acc@1_{short(m)}": emb_acc[m] / n for m in MINERS}
    total = sum(errors.values()) or 1
    out |= {f"err_{k}": v / total for k, v in errors.items()}
    return out


def fmt(m: dict) -> str:
    return "  ".join(f"{k}={v:.3f}" for k, v in m.items() if not k.startswith("err_"))
''')

md(r'''
## 6. Train
Run this cell to train. Re-running resumes from the latest checkpoint (same batches, same
negative samples). Interrupting the kernel saves a checkpoint first. The best ''' + P(
    "adapter by\n`select_metric` is kept in `best_adapter/`",
    "weights by\n`select_metric` are kept in `model/`") + r'''; every log line also goes to `history.jsonl`.

To start a run over, delete its `artifacts/models/<run_name>/` folder or pick a new `run_name`.
''')

code(r'''
''' + D(r'''def log_history(entry: dict) -> None:
    with HISTORY.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")''', r'''HISTORY_LINES: list[str] = []  # history.jsonl in memory: Volumes can't append, so it's rewritten whole


def log_history(entry: dict) -> None:
    HISTORY_LINES.append(json.dumps(entry))
    write_file(HISTORY, "\n".join(HISTORY_LINES) + "\n")''') + r'''


def latest_checkpoint() -> Path | None:
    if not CKPT_POINTER.exists():
        return None
    d = CKPT_SLOTS[json.loads(CKPT_POINTER.read_text())["slot"]]
    return d if (d / "trainer_state.pt").exists() else None


def save_checkpoint(state: dict) -> None:
    """Write the slot that isn't the latest, then point at it. If interrupted mid-write,
    the pointer still names the previous, complete checkpoint."""
    current = json.loads(CKPT_POINTER.read_text())["slot"] if CKPT_POINTER.exists() else "b"
    slot = "b" if current == "a" else "a"
    d = CKPT_SLOTS[slot]
    clear_dir(d)  # the slot being written is never the one the pointer names
    model.save_pretrained(d)
''' + P(r"""    write_file(d / "trainer_state.pt",
               torch_bytes({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), **state}))""",
        r"""    saved = {"scheduler": scheduler.state_dict(), **state}
    if CFG["save_optimizer"]:
        saved["optimizer"] = optimizer.state_dict()
    write_file(d / "trainer_state.pt", torch_bytes(saved))""") + r'''
    write_file(d / RUN_CFG, json.dumps(CFG, indent=1))
    tmp = CKPT_POINTER.with_suffix(".tmp")
    write_file(tmp, json.dumps({"slot": slot, "step": state["step"]}))
    replace_file(tmp, CKPT_POINTER)


def lr_lambda(step: int) -> float:
    warm = max(1, int(TOTAL_STEPS * CFG["warmup_ratio"]))
    if step < warm:
        return (step + 1) / warm
    progress = (step - warm) / max(1, TOTAL_STEPS - warm)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def group_loss(batch_groups: list[dict], rng: random.Random) -> tuple[torch.Tensor, dict]:
    """Listwise CE (gold vs its group) + pointwise_weight * yes/no BCE, for one forward pass."""
    qs, ds, sizes = [], [], []
    for g in batch_groups:
        docs, _ = group_pairs(g, rng)
        qs += [g["title"]] * len(docs)
        ds += docs
        sizes.append(len(docs))
    s = pair_scores(model, qs, ds)
    listwise, pos = [], 0
    labels = torch.zeros_like(s)
    for size in sizes:
        logits = s[pos : pos + size] / CFG["listwise_temperature"]
        listwise.append(torch.logsumexp(logits, 0) - logits[0])  # CE with the gold at index 0
        labels[pos] = 1.0
        pos += size
    lw = torch.stack(listwise).mean()
    pw = F.binary_cross_entropy_with_logits(s, labels) if CFG["pointwise_weight"] else s.new_zeros(())
    loss = lw + CFG["pointwise_weight"] * pw
    return loss, {"listwise": lw.item(), "pointwise": pw.item(), "pairs": len(qs)}


BATCHES_PER_EPOCH = len(epoch_batches(0))
STEPS_PER_EPOCH = math.ceil(BATCHES_PER_EPOCH / CFG["grad_accum"])
TOTAL_STEPS = STEPS_PER_EPOCH * CFG["epochs"]
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                              lr=CFG["lr"], weight_decay=CFG["weight_decay"])
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

state = {"step": 0, "epoch": 0, "batch": 0, "best": None, "best_step": None, "bad_evals": 0, "baseline": None}
CKPT = latest_checkpoint()
if CKPT:
    saved_cfg = json.loads((CKPT / RUN_CFG).read_text())
    changed = [k for k in CFG if k not in ("epochs", "eval_every", "save_every", "log_every", "push_to_hub", "root",
                                           "early_stop_patience", "use_drive", "drive_dir", "val_limit",
                                           "eval_batch_size", "hf_data_repo", "save_optimizer")
               and saved_cfg.get(k) != CFG[k]]
    if changed:
        raise RuntimeError(f"checkpoint was made with different settings {changed}; use a new run_name")
''' + P(r"""    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(model, load_file(CKPT / "adapter_model.safetensors"))
    saved = torch.load(CKPT / "trainer_state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(saved.pop("optimizer"))""", r"""    model.load_state_dict(AutoModelForCausalLM.from_pretrained(CKPT, dtype=torch.float32).state_dict())
    saved = torch.load(CKPT / "trainer_state.pt", map_location="cpu", weights_only=False)
    if "optimizer" in saved:
        optimizer.load_state_dict(saved.pop("optimizer"))
    else:
        print("checkpoint has no optimizer state (save_optimizer=False): AdamW moments restart from zero")""") + r'''
    scheduler.load_state_dict(saved.pop("scheduler"))
    state.update(saved)
''' + D(r"""""", r"""    if HISTORY.exists():  # keep logging after the lines already saved
        HISTORY_LINES[:] = [l for l in HISTORY.read_text(encoding="utf-8").splitlines() if l.strip()]
""") + r'''    print(f"resuming at step {state['step']} (epoch {state['epoch']}, batch {state['batch']}), "
          f"best {CFG['select_metric']}={state['best']}")
else:
    shutil.rmtree(BEST_DIR, ignore_errors=True)
    HISTORY.unlink(missing_ok=True)
print(f"{BATCHES_PER_EPOCH} batches of {CFG['groups_per_batch']} groups / {CFG['grad_accum']} = "
      f"{STEPS_PER_EPOCH} steps/epoch x {CFG['epochs']} epochs = {TOTAL_STEPS} steps")


def evaluate_and_maybe_keep() -> bool:
    """Validate, log, keep the best weights. Returns True if training should stop early."""
    metrics = validate(model)
    log_history({"step": state["step"], "epoch": state["epoch"], "kind": "val", **metrics})
    score_ = metrics[CFG["select_metric"]]
    improved = state["best"] is None or score_ > state["best"]
    if improved:
        state.update(best=score_, best_step=state["step"], bad_evals=0)
        clear_dir(BEST_DIR)
        model.save_pretrained(BEST_DIR)
    else:
        state["bad_evals"] += 1
    tqdm.write(f"[val step {state['step']}] {fmt(metrics)}" + ("  *best*" if improved else ""))
    patience = CFG["early_stop_patience"]
    return bool(patience and state["bad_evals"] >= patience)


FINISHED = state["epoch"] >= CFG["epochs"] or state.get("early_stopped", False)
if FINISHED:
    print("this run already finished (raise `epochs` to continue it, or use a new run_name)")
elif state["baseline"] is None:
    state["baseline"] = validate(model)  # no step taken yet: this is the base reranker
    log_history({"step": 0, "epoch": 0, "kind": "val", **state["baseline"]})
    print(f"[baseline] {fmt(state['baseline'])}")

model.train()
stop = FINISHED
running = []
bar = tqdm(total=TOTAL_STEPS, initial=state["step"], desc="train", disable=stop)
try:
    while state["epoch"] < CFG["epochs"] and not stop:
        batches = epoch_batches(state["epoch"])
        while state["batch"] < len(batches) and not stop:
            optimizer.zero_grad(set_to_none=True)
            parts_ = []
            n_acc = min(CFG["grad_accum"], len(batches) - state["batch"])
            for a in range(n_acc):  # one optimizer step = grad_accum forward passes
                bi = state["batch"] + a
                rng = random.Random(f"{CFG['seed']}-{state['epoch']}-{bi}")  # same negatives on resume
                loss, info = group_loss([train_groups[i] for i in batches[bi]], rng)
                (loss / n_acc).backward()
                parts_.append((loss.item(), info["listwise"], info["pointwise"]))
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], CFG["grad_clip"])
            optimizer.step()
            scheduler.step()

            state["step"] += 1
            state["batch"] += n_acc
            running += parts_
            bar.update(1)

            if state["step"] % CFG["log_every"] == 0:
                l, lw, pw = (float(np.mean(x)) for x in zip(*running))
                log_history({"step": state["step"], "epoch": state["epoch"], "kind": "train", "loss": l,
                             "listwise": lw, "pointwise": pw, "lr": scheduler.get_last_lr()[0]})
                bar.set_postfix(loss=f"{l:.4f}")
                running = []
            if state["step"] % CFG["eval_every"] == 0:
                stop = evaluate_and_maybe_keep()
            if state["step"] % CFG["save_every"] == 0:
                save_checkpoint(state)
        if not stop:
            state["epoch"] += 1
            state["batch"] = 0
    if not FINISHED:
        if stop:
            state["early_stopped"] = True
        elif state["step"] % CFG["eval_every"] != 0:  # final eval unless one just ran
            evaluate_and_maybe_keep()
        save_checkpoint(state)
    print(f"done: best {CFG['select_metric']}={state['best']:.4f} at step {state['best_step']}")
except KeyboardInterrupt:
    save_checkpoint(state)
    print(f"interrupted at step {state['step']}; checkpoint saved. Re-run this cell to resume.")
finally:
    bar.close()
''')

md("## 7. Results\nReads `history.jsonl`, so it works after a reconnect or for a finished run.")

code(r'''
import matplotlib.pyplot as plt


def load_history(run_dir: Path) -> tuple[list[dict], list[dict]]:
    lines = [json.loads(l) for l in (run_dir / "history.jsonl").read_text().splitlines() if l.strip()]
    return [l for l in lines if l["kind"] == "train"], [l for l in lines if l["kind"] == "val"]


train_log, val_log = load_history(RUN_DIR)
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
if train_log:
    for key in ("loss", "listwise", "pointwise"):
        axes[0].plot([e["step"] for e in train_log], [e[key] for e in train_log], label=key)
    axes[0].set(title="train loss", xlabel="step")
    axes[0].legend()
for key in ("acc@1", "mrr", *[f"emb_acc@1_{short(m)}" for m in MINERS]):
    if val_log and key in val_log[0]:
        axes[1].plot([e["step"] for e in val_log], [e[key] for e in val_log], marker="o", label=key)
axes[1].set(title="validation (within group)", xlabel="step")
axes[1].legend()
for key in ("p_yes_gold", "p_yes_neg", "top1_ancestor"):
    axes[2].plot([e["step"] for e in val_log], [e[key] for e in val_log], marker="o", label=key)
axes[2].set(title="calibration / too-broad picks", xlabel="step")
axes[2].legend()
plt.tight_layout()
plt.show()

if val_log:
    base = val_log[0]  # step 0 = base reranker
    best = max(val_log[1:] or val_log, key=lambda e: e[CFG["select_metric"]])
    print(f"{'metric':<16}{'base':>8}{'best':>8}{'change':>9}   (best = step {best['step']})")
    for k in base:
        if k in ("step", "epoch", "kind") or k.startswith("err_"):
            continue
        print(f"{k:<16}{base[k]:>8.3f}{best.get(k, float('nan')):>8.3f}{best.get(k, float('nan')) - base[k]:>+9.3f}")
    print("top-1 errors by negative source (best):", {k[4:]: round(v, 3) for k, v in best.items() if k.startswith("err_")})
''')

md(r'''
## 8. Export and push
''' + P(r"""Merges the best adapter into the base weights, checks the merged model gives the same scores,
saves it to `artifacts/models/<run_name>/model/`""", r"""Loads the best weights by `select_metric` (already saved in `artifacts/models/<run_name>/model/`
during training), adds the tokenizer""") + r''', pushes it to the private Hub repo
`push_to_hub` (with the run's `summary.json`, `history.jsonl` and settings under `training/`),
and writes a reranker config for `rbc eval-rerank`.
''')

code(r'''
''' + P(r"""best_adapter = BEST_DIR if BEST_DIR.exists() else latest_checkpoint()
adapted = PeftModel.from_pretrained(load_base(), best_adapter).to(DEVICE)
merged = PeftModel.from_pretrained(load_base(), best_adapter).merge_and_unload().to(DEVICE)

_check_q = [g["title"] for g in val_groups[:4] for _ in range(4)]
_check_d = [p for g in val_groups[:4] for p in group_pairs(g, None)[0][:4]]
a = 1 / (1 + np.exp(-score(adapted, _check_q, _check_d)))
m_ = 1 / (1 + np.exp(-score(merged, _check_q, _check_d)))
diff = float(np.abs(a - m_).max())
print(f"merged vs adapter: max P(yes) difference {diff:.5f}")
assert diff < MATCH_MAX_DIFF, "merged model differs from the adapter model"
del adapted

clear_dir(MODEL_DIR)
merged.save_pretrained(MODEL_DIR, safe_serialization=True)
tokenizer.save_pretrained(MODEL_DIR)
size = sum(f.stat().st_size for f in MODEL_DIR.rglob("*") if f.is_file()) / 1e9
print(f"saved merged model -> {MODEL_DIR} ({size:.2f} GB)")""", r"""import tempfile

if "optimizer" in globals():
    del optimizer  # its state is ~2x the weights; free that memory before loading the final model
if DEVICE.type == "cuda":
    torch.cuda.empty_cache()

src = BEST_DIR if (BEST_DIR / "config.json").exists() else latest_checkpoint()
merged = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32).to(DEVICE)  # same name as the LoRA notebook
merged.eval()
if src != MODEL_DIR:  # no validation ran: export the latest checkpoint instead
    clear_dir(MODEL_DIR)
    merged.save_pretrained(MODEL_DIR, safe_serialization=True)
with tempfile.TemporaryDirectory() as _tmp:  # tokenizer files: written fresh, one whole file each
    tokenizer.save_pretrained(_tmp)
    for f in Path(_tmp).iterdir():
        write_file(MODEL_DIR / f.name, f.read_bytes())
size = sum(f.stat().st_size for f in MODEL_DIR.rglob("*") if f.is_file()) / 1e9
print(f"final model: best {CFG['select_metric']} at step {state.get('best_step')} -> {MODEL_DIR} ({size:.2f} GB)")""") + r'''

summary = {"config": CFG, "best_step": state.get("best_step"), "best": state.get("best"),
           "baseline": state.get("baseline"), "best_val": max(val_log[1:] or val_log, key=lambda e: e[CFG["select_metric"]])
           if val_log else None}
write_file(RUN_DIR / "summary.json", json.dumps(summary, indent=1))

model_ref = str(MODEL_DIR.relative_to(OUT_ROOT)) if MODEL_DIR.is_relative_to(OUT_ROOT) else str(MODEL_DIR)
if CFG["push_to_hub"]:
    from huggingface_hub import HfApi
    merged.push_to_hub(CFG["push_to_hub"], private=True)
    tokenizer.push_to_hub(CFG["push_to_hub"], private=True)
    api = HfApi()
    for f in ("summary.json", "history.jsonl"):
        if (RUN_DIR / f).exists():
            api.upload_file(path_or_fileobj=str(RUN_DIR / f), path_in_repo=f"training/{f}",
                            repo_id=CFG["push_to_hub"], repo_type="model")
    model_ref = CFG["push_to_hub"]
    print(f"pushed -> https://huggingface.co/{CFG['push_to_hub']} (private)")

reranker_cfg = {"reranker": {"model": model_ref, "instruction": CFG["instruction"], "max_length": CFG["max_length"],
                             "batch_size": 16, "device": "auto", "dtype": "fp32"}}
cfg_path = RUN_DIR / f"reranker_{CFG['run_name']}.yaml"
write_file(
    cfg_path,
    f"# Fine-tuned reranker from notebooks/finetune_reranker.ipynb (run {CFG['run_name']}, best step "
    f"{state.get('best_step')}).\n# Copy to configs/ in the project, then:\n"
    f"#   uv run rbc eval-rerank --config configs/encoder_full_en_masking_v1.yaml --reranker configs/{cfg_path.name} "
    f"--dataset shopify_test --k 20" + (" --translated\n" if CFG["title_field"] == "title_en" else "\n")
    + yaml.safe_dump(reranker_cfg, sort_keys=False, allow_unicode=True, width=1000)
)
print(f"wrote {cfg_path}")
''')

md("## 9. Try it\nOne validation group, ordered by the " + P("merged", "final") + " model; `*` marks the gold.")

code(r'''
g = val_groups[0]
docs, ids = group_pairs(g, None)
p = 1 / (1 + np.exp(-score(merged, [g["title"]] * len(docs), docs)))
print(g["title"])
for j in np.argsort(-p):
    print(f"  {p[j]:.3f} {'*' if j == 0 else ' '} {docs[j]}")
''')

if COLAB:
    md(r'''
    ## 10. Colab: flush Drive before closing
    Drive uploads in the background, so a file can look saved in Colab before it has reached
    Drive. Run this before ending the session to make sure everything is written.
    ''')

    code(r'''
    if USE_DRIVE:
        from google.colab import drive
        drive.flush_and_unmount()
        print("Drive flushed and unmounted (re-run the Colab cell to mount it again)")
    else:
        print("not using Drive: nothing to do")
    ''')


# The full variant gets its own run name and Hub repo (they sit inside nested string literals
# above, so they're renamed here rather than spliced in with P()).
FULL_RENAMES = (("rerank-lora-en-v1", "rerank-full-en-v1"), ("reranker-lora-en-v1", "reranker-full-en-v1"),
                ("(checkpoints, adapters, merged model, history)", "(checkpoints, best model, history)"),
                ("(checkpoints, adapters, model)", "(checkpoints, best model)"))


def build(out: Path) -> None:
    cells = []
    for kind, src in CELLS:
        if FULL:
            for a, b in FULL_RENAMES:
                src = src.replace(a, b)
        lines = src.splitlines(keepends=True)
        cell = {"cell_type": kind, "metadata": {}, "source": lines}
        if kind == "code":
            cell |= {"execution_count": None, "outputs": []}
        cells.append(cell)
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    out_arg = next((a for a in sys.argv[1:] if a.endswith(".ipynb")), None)
    build(Path(out_arg) if out_arg else Path(__file__).resolve().parent / NB_NAME)
