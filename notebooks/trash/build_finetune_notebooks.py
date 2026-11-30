"""Builds the fine-tuning notebooks from the cell sources below.

    python notebooks/build_finetune_notebooks.py lora   # -> notebooks/finetune_lora.ipynb
    python notebooks/build_finetune_notebooks.py full   # -> notebooks/finetune_full.ipynb

Both notebooks share every cell (Colab setup, paths, data, negatives, validation, training
loop) except the model, checkpoint and export parts, which are written as P(lora, full).
Edit this file, not the .ipynb files, and rebuild both.
"""

import json
import sys
from pathlib import Path

MODE = sys.argv[1] if len(sys.argv) > 1 else "lora"
if MODE not in ("lora", "full"):
    raise SystemExit("usage: build_finetune_notebooks.py lora|full [out.ipynb]")
FULL = MODE == "full"
NB_NAME = f"finetune_{MODE}.ipynb"


def P(lora: str, full: str) -> str:
    """The LoRA or the full fine-tuning version of a piece of cell source."""
    return full if FULL else lora


CELLS: list[tuple[str, str]] = []


def md(s: str) -> None:
    CELLS.append(("markdown", s.strip("\n")))


def code(s: str) -> None:
    CELLS.append(("code", s.strip("\n")))


md(r'''
# ''' + P(r"""LoRA""", r"""Full""") + r''' contrastive fine-tuning: Qwen3-Embedding-0.6B → Google Product Taxonomy

Fine-tunes the embedding model so a product title (with the retrieval instruction) lands
closest to its Google Product Taxonomy (GPC) category. Self-contained: needs only this
notebook, `requirements-finetune.txt`, and two data files.

**Method.** ''' + P(r"""Only LoRA adapters are trained""", r"""All weights are trained (optionally keeping the token-embedding matrix frozen)""") + r'''; one encoder embeds both titles (with the
instruction) and categories (full path, no instruction), with last-token pooling and L2
normalisation, exactly like the project's `TorchEncoder`. Per batch, each title is
contrasted (InfoNCE, temperature τ) against the batch's *unique* candidate categories: all
gold categories plus all hard negatives. Candidates *below* a title's gold category are masked
out, since they aren't wrong. With `mask_hierarchy="descendants"` (the default), candidates
*above* it (its parent, ...) count as wrong, and `ancestor_negatives` adds them on purpose, so
the model learns to prefer the specific category over its parent. That only applies to titles
whose Shopify label matched GPC exactly; for labels that were cut back to a GPC ancestor, the
real category may be deeper, so both directions stay masked.

**Files** (paths relative to the project root, which is found automatically):

| file | where it comes from |
|---|---|
| `data/processed/negatives/train_negatives_en.jsonl` | `rbc translate-negatives`; upload it, or set `hf_data_repo` to download it |
| `data/raw/google_product_taxonomy.txt` | upload it (in the code bundle) |

**Setup:** none. Cell 0 installs whatever is missing into this kernel, so Run All works on a
fresh pod or Colab. (`pip install -r requirements-finetune.txt` beforehand does the same.)
For `hf_data_repo` / `push_to_hub`, set `HF_TOKEN` or run `hf auth login` in a terminal.

**Sections:** 0 install · 1 config · 1b Colab · 2 setup · 3 taxonomy · 4 data · 5 negatives & batches ·
6 model · 7 validation · 8 train · 9 results · 10 export · 11 try it · 12 Colab: flush Drive

**On Google Colab:** pick a GPU runtime, put the data files in a Drive folder (default
`MyDrive/retrieval-based-classification/`, keeping the paths above, e.g. `MyDrive/retrieval-based-classification/data/raw/google_product_taxonomy.txt`),
and Run All. The notebook mounts Drive (Colab asks for permission), installs only what Colab
lacks (cell 0), reads `HF_TOKEN` from Colab Secrets if set, and
writes the run folder to Drive, so checkpoints survive disconnects. Re-open and Run All to resume.

Re-running the training cell resumes from the last checkpoint. Interrupting the kernel
(■) saves a checkpoint before stopping. Each run writes to `artifacts/models/<run_name>/`
(under the Drive folder on Colab).
''' + P(r"""""", r"""
**Storage.** A full checkpoint holds the fp32 weights plus AdamW's state, about 7 GB. Two
checkpoint slots plus the best model come to about 17 GB, more than a free 15 GB Drive. Set
`save_optimizer=False` for weights-only checkpoints (about 2.4 GB each, about 7 GB in total);
resuming then restarts AdamW's moment estimates, so a resumed run is no longer identical to an
uninterrupted one. Save less often than with LoRA: each save writes several GB to Drive.""") + r'''
''')

md(r"""
## 0. Install
Installs the pinned packages this notebook needs into the running kernel, skipping any that are
already present. An existing `torch` is never replaced (it is built for this machine's CUDA), and
`transformers` is upgraded only if older than 5. If it says to restart, restart the kernel and Run All.
""")

code(r"""
import subprocess, sys
from importlib.metadata import PackageNotFoundError, version

PINS = {
    "torch": "2.15.0",
    "transformers": "5.23.0",
""" + P(r'''    "peft": "0.22.0",
''', r'''''') + r"""    "safetensors": "0.8.0",
    "huggingface-hub": "2.4.0",
    "numpy": "2.5.5",
    "pyyaml": "6.0.3",
    "tqdm": "4.70.1",
    "matplotlib": "3.11.2",
    "ipywidgets": "8.1.9",
    # "mlflow": "3.18.0",  # only if use_mlflow=True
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
    stale = [p.split("==")[0] for p in need if p.split("==")[0].replace("-", "_") in sys.modules]
    if stale:
        print(f"{stale} were already imported: restart the kernel, then Run All again")
    else:
        print("done")
else:
    print("all packages present:", ", ".join(f"{p} {installed(p)}" for p in PINS))
""")

md("## 1. Config\nThe only cell to edit between runs. Give every run its own `run_name`.")

code(r'''
import json, os

CFG = dict(
    run_name="''' + P(r"""ft-llm-en-v2-anc""", r"""full-llm-en-v2-anc""") + r'''",

    # Model: same settings as configs/encoder.yaml, so the result drops into the index/eval tools.
    base_model="Qwen/Qwen3-Embedding-0.6B",
    query_prefix=("Instruct: Given an e-commerce product title or shopping search query, retrieve the "
                  "Google Product Taxonomy category that best describes the product\nQuery:"),
    passage_prefix="",
    max_length=128,

''' + P(r"""    # LoRA
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.0,
    lora_targets=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
""", r"""    # Full fine-tuning: every weight trains. fp32 weights + gradients + AdamW state are about
    # 10 GB of GPU memory before activations (fits a 24 GB L4 / 4090 with grad_checkpointing).
    freeze_embeddings=False,      # True = keep the 151k x 1024 token-embedding matrix (~155M params) frozen
    save_optimizer=True,          # False = weights-only checkpoints (~2.4 GB, not ~7 GB); resume restarts AdamW moments
""") + r'''
    # Hard negatives
    strategy="llm",               # "llm" (LLM picks) | "random" (random s/c/x from the tree) | "none" (in-batch only)
    types=["s", "c", "x"],        # s = sibling, c = cousin, x = cross-branch
    n_hard=3,                     # hard negatives per title (slots cycle through `types`), or "all" = every valid LLM pick
    pick="random",                # which LLM pick fills a slot: "random" or "first" (the LLM's hardest)
    fill=["other_types", "taxonomy"],  # when a row lacks a type: other LLM types, then random tree category
    # Lineage of the gold. One-sided masking and ancestor negatives only apply to rows whose label
    # matched GPC exactly (levels_dropped == 0); cut-back labels keep both directions masked.
    mask_hierarchy="descendants", # "descendants": hide only categories below the gold (ancestors count
                                  # as wrong, against parent drift) | True: hide ancestors + descendants
                                  # (v1 runs) | False: hide nothing
    ancestor_negatives=1,         # add the gold's parent (1), + grandparent (2), ... as negatives; 0 = off
    max_per_category_per_epoch=None,  # cap how often one category is a positive per epoch (None = no cap)

    # Optimisation
    epochs=2,
    batch_size=64,
    lr=''' + P(r"""1e-4""", r"""2e-5""") + r''',
    weight_decay=0.01,
    warmup_ratio=0.05,
    temperature=0.05,
    grad_clip=1.0,
    grad_checkpointing=True,
    precision="auto",             # "auto": bf16 autocast on CUDA, fp32 elsewhere | "fp32" | "bf16"

    # Validation, checkpoints, logging
    val_fraction=0.05,
    select_metric="mrr@10",       # best checkpoint by this validation metric
    eval_every=''' + P(r"""100""", r"""200""") + r''',               # steps
    save_every=''' + P(r"""100""", r"""400""") + r''',               # steps
    log_every=10,                 # steps
    early_stop_patience=None,     # stop after N evals without improvement (None = never)
    eval_batch_size=256,
    seed=0,
    limit=None,                   # use only this many training rows (smoke tests)
    val_limit=None,               # use only this many validation rows (smoke tests)
    use_mlflow=False,             # also log params/metrics to MLflow (./mlflow)

    # Data
    negatives_file="data/processed/negatives/train_negatives_en.jsonl",  # train_negatives.jsonl = original titles
    title_field="title_en",       # "title_en" (English, from `rbc translate-negatives`) | "title" (original)
    taxonomy_file="data/raw/google_product_taxonomy.txt",
    hf_data_repo=None,            # e.g. "swu612/rbc-data": download the negatives if they aren't on disk
    hf_data_path="negatives/train_negatives_en.jsonl",

    # Output
    out_dir="artifacts/models",
    table_prefix="qwen3-embedding-0.6B-1024D",   # index table for this run = <prefix>-<run_name>
    push_to_hub=None,             # e.g. "''' + P(r"""swu612/rbc-qwen3-emb-lora-en-v2-anc""", r"""swu612/rbc-qwen3-emb-full-en-v2-anc""") + r'''" (private); None = don't push
    root=None,                    # project root; None = find it from the working directory

    # Google Colab: mount Drive and keep the run folder (checkpoints, adapters, model) there
    use_drive="auto",             # "auto" = only on Colab | True | False
    drive_dir="retrieval-based-classification",  # folder inside MyDrive; the data files can live here too
)

# For headless runs: FT_CFG_OVERRIDES='{"run_name": "x", "epochs": 1}' overrides any key.
CFG.update(json.loads(os.environ.get("FT_CFG_OVERRIDES", "{}")))
CFG
''')

md(r'''
## 1b. Colab (skipped elsewhere)
Mounts Google Drive and picks up `HF_TOKEN` from
Colab Secrets (key icon in the left sidebar) for the data download and `push_to_hub`.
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
            print("no HF_TOKEN in Colab Secrets (only needed for hf_data_repo / push_to_hub)")
else:
    print("not on Colab: nothing to do")
''')

md("## 2. Setup")

code(r'''
import math, random, shutil, time
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
''' + P(r"""from peft import LoraConfig, PeftModel, get_peft_model
""", r"""""") + r'''from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer


def find_root() -> Path:
    """Where the data files are: ``root`` if set, else the Drive folder (Colab), else the
    working directory or one of its parents."""
    if CFG["root"]:
        return Path(CFG["root"]).resolve()
    here = Path.cwd().resolve()
    candidates = ([DRIVE_ROOT] if DRIVE_ROOT else []) + [here, *here.parents]
    for d in candidates:
        if (d / CFG["negatives_file"]).exists() or (d / CFG["taxonomy_file"]).exists():
            return d
    for d in candidates:
        if (d / "requirements-finetune.txt").exists() or (d / "pyproject.toml").exists():
            return d
    return DRIVE_ROOT or here


ROOT = find_root()
OUT_ROOT = DRIVE_ROOT or ROOT              # outputs go to Drive on Colab
RUN_DIR = OUT_ROOT / CFG["out_dir"] / CFG["run_name"]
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


# Vectors must agree this closely in the match checks (bf16 adds a little rounding noise).
MATCH_MIN_COS = 0.99 if AMP_DTYPE else 0.999


def autocast():
    """bf16 autocast for the forward pass on GPU; weights ''' + P(r"""(incl. LoRA) """, r"""""") + r'''stay fp32."""
    return torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE) if AMP_DTYPE else nullcontext()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


seed_everything(CFG["seed"])
print(f"data:   {ROOT}")
print(f"run:    {RUN_DIR}" + ("  (Google Drive)" if DRIVE_ROOT else ""))
print(f"device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)}, "
      f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB)" if DEVICE.type == "cuda" else ""))
print(f"precision: {'bf16 autocast' if AMP_DTYPE else 'fp32'}")
''' + P(r"""import peft, transformers
print(f"torch {torch.__version__} | transformers {transformers.__version__} | peft {peft.__version__}")""", r"""import transformers
print(f"torch {torch.__version__} | transformers {transformers.__version__}")""") + r'''
''')

md(r'''
## 3. Taxonomy
Parsed from the raw file. The negative types match the generation job: **s** same parent,
**c** same top-level branch but a different parent, **x** a different top-level branch.
''')

code(r'''
SEP = " > "


class Taxonomy:
    def __init__(self, path: Path):
        self.path_of: dict[int, tuple[str, ...]] = {}
        for raw in Path(path).read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            cat_id, _, cat_path = line.partition(" - ")
            self.path_of[int(cat_id)] = tuple(cat_path.split(SEP))
        self.ids = sorted(self.path_of)
        self.id_of = {p: i for i, p in self.path_of.items()}
        self.text = {i: SEP.join(p) for i, p in self.path_of.items()}
        self.by_parent: dict[tuple, list[int]] = defaultdict(list)
        self.by_root: dict[str, list[int]] = defaultdict(list)
        for i, p in self.path_of.items():
            self.by_parent[p[:-1]].append(i)
            self.by_root[p[0]].append(i)
        self._pools: dict[tuple[int, str], list[int]] = {}

    def related(self, a: int, b: int) -> bool:
        """a == b, or one is an ancestor of the other."""
        pa, pb = self.path_of[a], self.path_of[b]
        n = min(len(pa), len(pb))
        return pa[:n] == pb[:n]

    def is_descendant(self, c: int, of: int) -> bool:
        """c is strictly below ``of``."""
        pc, po = self.path_of[c], self.path_of[of]
        return len(pc) > len(po) and pc[: len(po)] == po

    def ancestors(self, i: int, levels: int) -> list[int]:
        """Up to ``levels`` ancestors of ``i``, nearest first (the parent, then the grandparent, ...)."""
        p = self.path_of[i]
        return [self.id_of[p[:k]] for k in range(len(p) - 1, max(0, len(p) - 1 - levels), -1)]

    def pool(self, gold: int, neg_type: str) -> list[int]:
        """All categories of one negative type for ``gold`` (never related to it)."""
        key = (gold, neg_type)
        if key not in self._pools:
            p = self.path_of[gold]
            if neg_type == "s":
                cands = self.by_parent[p[:-1]]
            elif neg_type == "c":
                cands = [i for i in self.by_root[p[0]] if self.path_of[i][:-1] != p[:-1]]
            elif neg_type == "x":
                cands = [i for root, ids in self.by_root.items() if root != p[0] for i in ids]
            else:
                raise ValueError(neg_type)
            self._pools[key] = [i for i in cands if not self.related(gold, i)]
        return self._pools[key]


TAX = Taxonomy(ROOT / CFG["taxonomy_file"])
print(f"{len(TAX.ids):,} categories, {len(TAX.by_root)} top-level")
''')

md("## 4. Data\nLoads the LLM hard negatives, drops unusable rows, and splits train / validation by `row_id` with the seed.")

code(r'''
neg_path = ROOT / CFG["negatives_file"]
if not neg_path.exists():
    if not CFG["hf_data_repo"]:
        raise FileNotFoundError(f"{neg_path} not found; upload it or set hf_data_repo")
    from huggingface_hub import hf_hub_download
    cached = hf_hub_download(CFG["hf_data_repo"], CFG["hf_data_path"], repo_type="dataset")
    neg_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cached, neg_path)
    print(f"downloaded {CFG['hf_data_repo']}/{CFG['hf_data_path']}")

rows, dropped = [], Counter()
with neg_path.open(encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            dropped["bad_json"] += 1
            continue
        if CFG["title_field"] not in r:
            raise KeyError(f"{neg_path.name} has no {CFG['title_field']!r} field; for English titles use "
                           f"train_negatives_en.jsonl (`rbc translate-negatives`), or set title_field='title'")
        if (CFG["mask_hierarchy"] == "descendants" or CFG["ancestor_negatives"]) and "levels_dropped" not in r:
            raise KeyError(f"{neg_path.name} has no 'levels_dropped' field (needed for one-sided masking / "
                           f"ancestor negatives); re-run `rbc translate-negatives`, or set mask_hierarchy=True "
                           f"and ancestor_negatives=0")
        title, gold = (r.get(CFG["title_field"]) or "").strip(), r.get("label_id")
        if not title:
            dropped["empty_title"] += 1
            continue
        if gold not in TAX.path_of:
            dropped["unknown_label"] += 1
            continue
        neg = {}
        for t in ("s", "c", "x"):
            # Re-check every pick: must exist and must not be the gold or in its lineage.
            neg[t] = [n for n in (r.get("neg") or {}).get(t, []) if n in TAX.path_of and not TAX.related(gold, n)]
        # exact: the Shopify label matched GPC, so the gold's ancestors really are too broad.
        rows.append({"row_id": r["row_id"], "title": title, "gold": gold, "neg": neg,
                     "exact": r.get("levels_dropped") == 0})

order = list(range(len(rows)))
random.Random(CFG["seed"]).shuffle(order)
n_val = max(1, round(len(rows) * CFG["val_fraction"]))
val_rows = [rows[i] for i in order[:n_val]]
train_rows = [rows[i] for i in order[n_val:]]
if CFG["limit"]:
    train_rows = train_rows[: CFG["limit"]]
if CFG["val_limit"]:
    val_rows = val_rows[: CFG["val_limit"]]

train_golds = {r["gold"] for r in train_rows}
full = {t: sum(len(r["neg"][t]) >= 3 for r in train_rows) / max(1, len(train_rows)) for t in "scx"}
if CFG["mask_hierarchy"] not in (True, False, "descendants"):
    raise ValueError('mask_hierarchy must be True, False or "descendants"')
print(f"{len(rows):,} usable rows (dropped {dict(dropped) or 'none'}); "
      f"{sum(r['exact'] for r in rows):,} with an exact GPC label (one-sided mask / ancestor negatives apply)")
print(f"train {len(train_rows):,} | val {len(val_rows):,} | {len(train_golds):,} distinct gold categories in train")
print("rows with a full set of 3: " + ", ".join(f"{t} {v:.1%}" for t, v in full.items()))
print(f"val rows whose category never appears in train: {sum(r['gold'] not in train_golds for r in val_rows)}")
''')

md(r'''
## 5. Hard negatives and batches
Each title gets `n_hard` slots, cycling through `types`. A slot is filled, in order, by:
1. an LLM pick of that type,
2. an LLM pick of another selected type (`fill: other_types`; never in single-type runs),
3. a random category of that type from the taxonomy (`fill: taxonomy`),
4. nothing (rare: no valid category exists).

Negatives are resampled every epoch, deterministically from `(seed, epoch, batch)`, so a resumed
run sees exactly the same batches.

**Lineage.** The LLM and taxonomy negatives never include the gold's ancestors or descendants. With
`ancestor_negatives=N`, titles whose label matched GPC exactly also get the gold's N nearest
ancestors as negatives. The mask (`mask_hierarchy`) then decides, per title, which lineage
candidates in the batch are hidden: `True` hides ancestors and descendants; `"descendants"` hides
only descendants for exact labels (both for cut-back labels).
''')

code(r'''
def sample_hard(row: dict, rng: random.Random, sources: Counter) -> list[int]:
    strategy, types, gold = CFG["strategy"], CFG["types"], row["gold"]
    if strategy == "none":
        return []
    if CFG["n_hard"] == "all":
        if strategy != "llm":
            raise ValueError('n_hard="all" only works with strategy="llm"')
        picks = list(dict.fromkeys(n for t in types for n in row["neg"][t]))
        sources["llm"] += len(picks)
        return picks

    take = (lambda xs: xs[0]) if CFG["pick"] == "first" else rng.choice
    slots = [types[i % len(types)] for i in range(CFG["n_hard"])]
    used, out = {gold}, []
    for t in slots:
        choice, source = None, None
        if strategy == "llm":
            cands = [n for n in row["neg"][t] if n not in used]
            if cands:
                choice, source = take(cands), "llm"
            elif "other_types" in CFG["fill"] and len(types) > 1:
                cands = [n for tt in types if tt != t for n in row["neg"][tt] if n not in used]
                if cands:
                    choice, source = take(cands), "llm_other_type"
        if choice is None and (strategy == "random" or "taxonomy" in CFG["fill"]):
            pool = TAX.pool(gold, t)
            for _ in range(min(20, len(pool))):  # rejection-sample a fresh one
                cand = rng.choice(pool)
                if cand not in used:
                    choice, source = cand, ("random" if strategy == "random" else "taxonomy_fill")
                    break
        if choice is None:
            sources["empty"] += 1
            continue
        used.add(choice)
        out.append(choice)
        sources[source] += 1
    return out


def epoch_batches(epoch: int) -> list[list[dict]]:
    """Shuffled batches for an epoch (same every time for the same seed and epoch)."""
    idx = list(range(len(train_rows)))
    random.Random(CFG["seed"] * 100_003 + epoch).shuffle(idx)
    cap = CFG["max_per_category_per_epoch"]
    if cap:
        seen = Counter()
        kept = []
        for i in idx:
            g = train_rows[i]["gold"]
            if seen[g] < cap:
                seen[g] += 1
                kept.append(i)
        idx = kept
    bs = CFG["batch_size"]
    batches = [[train_rows[i] for i in idx[s : s + bs]] for s in range(0, len(idx), bs)]
    return [b for b in batches if len(b) > 1]  # a 1-row batch has no in-batch negatives


def build_batch(batch: list[dict], epoch: int, b_idx: int, sources: Counter) -> dict:
    """Titles, unique candidate categories, target index per title, and the lineage mask."""
    rng = random.Random(hash((CFG["seed"], epoch, b_idx)))
    golds = [r["gold"] for r in batch]
    hard = [sample_hard(r, rng, sources) for r in batch]
    # The gold's parent (grandparent, ...) as explicit negatives, only for exact labels.
    anc = [TAX.ancestors(r["gold"], CFG["ancestor_negatives"]) if r["exact"] else [] for r in batch]
    sources["ancestor"] += sum(len(a) for a in anc)
    cand_ids = list(dict.fromkeys(golds + [n for hs in hard for n in hs] + [a for As in anc for a in As]))
    pos = {c: j for j, c in enumerate(cand_ids)}
    targets = torch.tensor([pos[g] for g in golds])
    mask = torch.zeros(len(batch), len(cand_ids), dtype=torch.bool)
    if CFG["mask_hierarchy"]:
        for i, (r, g) in enumerate(zip(batch, golds)):
            one_sided = CFG["mask_hierarchy"] == "descendants" and r["exact"]
            for j, c in enumerate(cand_ids):
                if c == g or not TAX.related(g, c):
                    continue
                if not one_sided or TAX.is_descendant(c, g):  # one-sided: ancestors stay as negatives
                    mask[i, j] = True
    return {
        "titles": [r["title"] for r in batch],
        "cand_ids": cand_ids,
        "cand_texts": [TAX.text[c] for c in cand_ids],
        "targets": targets,
        "mask": mask,
        "n_hard": sum(len(h) for h in hard),
        "n_anc": sum(len(a) for a in anc),
    }


# Preview one batch.
_src = Counter()
_b = build_batch(epoch_batches(0)[0], 0, 0, _src)
print(f"batch of {len(_b['titles'])} titles -> {len(_b['cand_ids'])} unique candidates "
      f"({_b['n_hard']} hard negatives drawn, {_b['n_anc']} ancestor negatives), "
      f"{_b['mask'].sum().item()} masked (title, candidate) pairs")
print("sources:", dict(_src))
_r = epoch_batches(0)[0][0]
print(f"\nexample title: {_r['title']!r}\n  gold: {TAX.text[_r['gold']]}")
for n in sample_hard(_r, random.Random(0), Counter()):
    print(f"  neg:  {TAX.text[n]}")
''')

md(r'''
## 6. Model
''' + P(r"""Base model + LoRA.""", r"""Base model, all weights trainable (except the token embeddings if `freeze_embeddings`).""") + r''' `embed()` is the training forward pass and mirrors the project's
`TorchEncoder` exactly: prefix + text, the same tokenizer call, last-token pooling, L2
normalisation.
''')

code(r'''
tokenizer = AutoTokenizer.from_pretrained(CFG["base_model"])


def load_base():
    return AutoModel.from_pretrained(CFG["base_model"], dtype=torch.float32)


def tokenize(texts: list[str], prefix: str):
    # Same call as encoders/base.py:BaseEncoder.encode.
    return tokenizer([prefix + t for t in texts], padding=True, truncation=True,
                     max_length=CFG["max_length"], return_tensors="pt")


def last_token_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # Same as encoders/base.py:pool(..., "last"); works with left or right padding.
    last = mask.shape[1] - 1 - mask.flip(1).argmax(dim=1)
    return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]


def embed(m, texts: list[str], prefix: str) -> torch.Tensor:
    batch = {k: v.to(DEVICE) for k, v in tokenize(texts, prefix).items()}
    with autocast():
        hidden = m(**batch, use_cache=False).last_hidden_state
    return F.normalize(last_token_pool(hidden.float(), batch["attention_mask"]), dim=-1)


@torch.no_grad()
def encode(m, texts: list[str], prefix: str, batch_size: int | None = None) -> torch.Tensor:
    """Inference: batches sorted by length like TorchEncoder; returns (N, D) on DEVICE."""
    was_training = m.training
    m.eval()
    bs = batch_size or CFG["eval_batch_size"]
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    out = [None] * len(texts)
    for s in range(0, len(texts), bs):
        idx = order[s : s + bs]
        vecs = embed(m, [texts[i] for i in idx], prefix)
        for k, i in enumerate(idx):
            out[i] = vecs[k]
    if was_training:
        m.train()
    return torch.stack(out)


''' + P(r"""model = get_peft_model(
    load_base(),
    LoraConfig(r=CFG["lora_r"], lora_alpha=CFG["lora_alpha"], lora_dropout=CFG["lora_dropout"],
               target_modules=CFG["lora_targets"], bias="none"),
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
**Match check against the project encoder.** If the project package is installed (e.g. this
notebook runs inside the repo), embed a few texts with `TorchEncoder` and with this
notebook's code (''' + P(r"""LoRA starts as a no-op""", r"""before any training step""") + r'''), and require identical vectors. Skipped otherwise.
''')

code(r'''
_texts = ["Mandalay Iron Bench Rocker", "usb-c charging cable 2m", "Home & Garden > Kitchen & Dining"]
try:
    from retrieval_based_classification.encoders import EncoderConfig, load_encoder
except ImportError:
    print("skipped: project package not installed (this notebook mirrors encoders/base.py)")
else:
    _ref = load_encoder(EncoderConfig(model=CFG["base_model"], pooling="last", normalize=True,
                                      query_prefix=CFG["query_prefix"], passage_prefix=CFG["passage_prefix"],
                                      max_length=CFG["max_length"], device="cpu"))
    for kind, prefix in (("query", CFG["query_prefix"]), ("passage", CFG["passage_prefix"])):
        a = torch.from_numpy(_ref.encode(_texts, kind=kind))
        with ''' + P(r"""model.disable_adapter()""", r"""nullcontext()""") + r''':
            b = encode(model, _texts, prefix).float().cpu()
        cos = (a * b).sum(-1)
        print(f"{kind}: min cosine vs TorchEncoder = {cos.min().item():.6f}")
        assert cos.min() > MATCH_MIN_COS, "training and inference embeddings differ"
    del _ref
''')

md(r'''
## 7. Validation
Embeds all categories and the validation titles with the current weights, searches exactly,
and scores the ranking with the same metrics as `rbc eval-retrieval`.
''')

code(r'''
KS = (1, 5, 10)
CAT_TEXTS = [TAX.text[i] for i in TAX.ids]
CAT_INDEX = torch.tensor(TAX.ids)


def shared_levels(a: tuple, b: tuple) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


@torch.no_grad()
def validate(m) -> dict:
    cats = encode(m, CAT_TEXTS, CFG["passage_prefix"])
    queries = encode(m, [r["title"] for r in val_rows], CFG["query_prefix"])
    top = (queries @ cats.T).topk(max(KS), dim=1).indices.cpu()
    ranked = CAT_INDEX[top].tolist()

    n = len(val_rows)
    hits = Counter()
    rr = 0.0
    levels = Counter()
    shared = pred_len = gold_len = 0
    rel = Counter()
    for row, preds in zip(val_rows, ranked):
        gold = row["gold"]
        rank = preds.index(gold) + 1 if gold in preds else None
        for k in KS:
            hits[k] += rank is not None and rank <= k
        rr += 1 / rank if rank else 0.0
        gp, tp = TAX.path_of[gold], TAX.path_of[preds[0]]
        for lv in (1, 2, 3):
            mm = min(lv, len(gp))
            levels[lv] += tp[:mm] == gp[:mm]
        s = shared_levels(tp, gp)
        shared, pred_len, gold_len = shared + s, pred_len + len(tp), gold_len + len(gp)
        rel["exact" if tp == gp else "ancestor" if gp[: len(tp)] == tp else "descendant" if tp[: len(gp)] == gp else "other"] += 1

    hp, hr = shared / pred_len, shared / gold_len
    out = {"acc@1": hits[1] / n, **{f"recall@{k}": hits[k] / n for k in KS if k > 1}, f"mrr@{max(KS)}": rr / n}
    out |= {f"level{lv}_acc@1": levels[lv] / n for lv in (1, 2, 3)}
    out["hier_f1@1"] = 2 * hp * hr / (hp + hr) if hp + hr else 0.0
    out |= {f"top1_{k}": rel[k] / n for k in ("exact", "ancestor", "descendant", "other")}
    return out


def fmt(m: dict) -> str:
    return "  ".join(f"{k}={v:.3f}" for k, v in m.items() if not k.startswith("top1_"))
''')

md(r'''
## 8. Train
Run this cell to train. Re-running resumes from the latest checkpoint (same batches, same negatives).
Interrupting the kernel saves a checkpoint first. ''' + P(r"""The best adapter by `select_metric` is kept
in `best_adapter/`.""", r"""The best weights by `select_metric` are kept
in `model/`.""") + r''' Every log line also goes to `history.jsonl`.

To start a run over from scratch, delete its `artifacts/models/<run_name>/` folder or pick a new `run_name`.
''')

code(r'''
def log_history(entry: dict) -> None:
    with HISTORY.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    if CFG["use_mlflow"]:
        import mlflow
        mlflow.log_metrics({k: v for k, v in entry.items() if isinstance(v, (int, float)) and k != "step"},
                           step=entry["step"])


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
''' + P(r"""    model.save_pretrained(d)  # overwrites the adapter files in place
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), **state},
               d / "trainer_state.pt")""", r"""    model.save_pretrained(d)  # overwrites the weights in place
    saved = {"scheduler": scheduler.state_dict(), **state}
    if CFG["save_optimizer"]:
        saved["optimizer"] = optimizer.state_dict()
    torch.save(saved, d / "trainer_state.pt")""") + r'''
    (d / RUN_CFG).write_text(json.dumps(CFG, indent=1))
    tmp = CKPT_POINTER.with_suffix(".tmp")
    tmp.write_text(json.dumps({"slot": slot, "step": state["step"]}))
    os.replace(tmp, CKPT_POINTER)


def lr_lambda(step: int) -> float:
    warm = max(1, int(TOTAL_STEPS * CFG["warmup_ratio"]))
    if step < warm:
        return (step + 1) / warm
    progress = (step - warm) / max(1, TOTAL_STEPS - warm)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


STEPS_PER_EPOCH = len(epoch_batches(0))
TOTAL_STEPS = STEPS_PER_EPOCH * CFG["epochs"]
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                              lr=CFG["lr"], weight_decay=CFG["weight_decay"])
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

state = {"step": 0, "epoch": 0, "batch": 0, "best": None, "best_step": None, "bad_evals": 0, "baseline": None}
CKPT = latest_checkpoint()
if CKPT:
    saved_cfg = json.loads((CKPT / RUN_CFG).read_text())
    changed = [k for k in CFG if k not in ("epochs", "eval_every", "save_every", "log_every", "use_mlflow",
                                           "push_to_hub", "root", "early_stop_patience", "use_drive", "drive_dir",
                                           "save_optimizer")
               and saved_cfg.get(k) != CFG[k]]
    if changed:
        raise RuntimeError(f"checkpoint was made with different settings {changed}; use a new run_name")
''' + P(r"""    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(model, load_file(CKPT / "adapter_model.safetensors"))
    saved = torch.load(CKPT / "trainer_state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(saved.pop("optimizer"))""", r"""    model.load_state_dict(AutoModel.from_pretrained(CKPT, dtype=torch.float32).state_dict())
    saved = torch.load(CKPT / "trainer_state.pt", map_location="cpu", weights_only=False)
    if "optimizer" in saved:
        optimizer.load_state_dict(saved.pop("optimizer"))
    else:
        print("checkpoint has no optimizer state (save_optimizer=False): AdamW moments restart from zero")""") + r'''
    scheduler.load_state_dict(saved.pop("scheduler"))
    state.update(saved)
    print(f"resuming at step {state['step']} (epoch {state['epoch']}, batch {state['batch']}), "
          f"best {CFG['select_metric']}={state['best']}")
else:
    shutil.rmtree(BEST_DIR, ignore_errors=True)
    HISTORY.unlink(missing_ok=True)
print(f"{STEPS_PER_EPOCH} steps/epoch x {CFG['epochs']} epochs = {TOTAL_STEPS} steps")

if CFG["use_mlflow"]:
    import mlflow
    mlflow.set_tracking_uri((OUT_ROOT / "mlflow").as_uri())
    mlflow.set_experiment("''' + P(r"""lora-finetune""", r"""full-finetune""") + r'''")
    mlflow.start_run(run_name=CFG["run_name"])
    mlflow.log_params({k: str(v) for k, v in CFG.items()})


def evaluate_and_maybe_keep() -> bool:
    """Validate, log, keep the best weights. Returns True if training should stop early."""
    metrics = validate(model)
    log_history({"step": state["step"], "epoch": state["epoch"], "kind": "val", **metrics})
    score = metrics[CFG["select_metric"]]
    improved = state["best"] is None or score > state["best"]
    if improved:
        state.update(best=score, best_step=state["step"], bad_evals=0)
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
    state["baseline"] = validate(model)  # no step taken yet: this is the base model
    log_history({"step": 0, "epoch": 0, "kind": "val", **state["baseline"]})
    print(f"[baseline] {fmt(state['baseline'])}")

model.train()
stop = FINISHED
sources = Counter()
running = []
bar = tqdm(total=TOTAL_STEPS, initial=state["step"], desc="train", disable=stop)
try:
    while state["epoch"] < CFG["epochs"] and not stop:
        batches = epoch_batches(state["epoch"])
        while state["batch"] < len(batches) and not stop:
            b = build_batch(batches[state["batch"]], state["epoch"], state["batch"], sources)
            q = embed(model, b["titles"], CFG["query_prefix"])
            p = embed(model, b["cand_texts"], CFG["passage_prefix"])
            scores = (q @ p.T / CFG["temperature"]).masked_fill(b["mask"].to(DEVICE), float("-inf"))
            loss = F.cross_entropy(scores, b["targets"].to(DEVICE))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p_ for p_ in model.parameters() if p_.requires_grad], CFG["grad_clip"])
            optimizer.step()
            scheduler.step()

            state["step"] += 1
            state["batch"] += 1
            running.append((loss.item(), len(b["cand_ids"]), b["n_hard"] / len(b["titles"])))
            bar.update(1)

            if state["step"] % CFG["log_every"] == 0:
                l, c, h = (float(np.mean(x)) for x in zip(*running))
                total = sum(sources.values()) or 1
                entry = {"step": state["step"], "epoch": state["epoch"], "kind": "train", "loss": l,
                         "lr": scheduler.get_last_lr()[0], "candidates_per_batch": c, "hard_per_title": h,
                         **{f"src_{k}": v / total for k, v in sources.items()}}
                log_history(entry)
                bar.set_postfix(loss=f"{l:.4f}", cands=f"{c:.0f}")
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
    if CFG["use_mlflow"]:
        import mlflow
        mlflow.end_run()
''')

md("## 9. Results\nReads `history.jsonl`, so it works after a reconnect or for a finished run.")

code(r'''
import matplotlib.pyplot as plt


def load_history(run_dir: Path) -> tuple[list[dict], list[dict]]:
    lines = [json.loads(l) for l in (run_dir / "history.jsonl").read_text().splitlines() if l.strip()]
    return [l for l in lines if l["kind"] == "train"], [l for l in lines if l["kind"] == "val"]


train_log, val_log = load_history(RUN_DIR)
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
if train_log:
    axes[0].plot([e["step"] for e in train_log], [e["loss"] for e in train_log])
    axes[0].set(title="train loss", xlabel="step")
for key in ("acc@1", "recall@10", "mrr@10", "hier_f1@1"):
    axes[1].plot([e["step"] for e in val_log], [e[key] for e in val_log], marker="o", label=key)
axes[1].set(title="validation", xlabel="step")
axes[1].legend()
for key in ("level1_acc@1", "level2_acc@1", "level3_acc@1"):
    axes[2].plot([e["step"] for e in val_log], [e[key] for e in val_log], marker="o", label=key)
axes[2].set(title="validation: right branch at level L", xlabel="step")
axes[2].legend()
plt.tight_layout()
plt.show()

if val_log:
    base = val_log[0]  # step 0 = base model
    # Same rule as training: the first eval with the highest score (the baseline isn't a candidate).
    best = max(val_log[1:] or val_log, key=lambda e: e[CFG["select_metric"]])
    print(f"{'metric':<16}{'base':>8}{'best':>8}{'change':>9}   (best = step {best['step']})")
    for k in base:
        if k in ("step", "epoch", "kind"):
            continue
        print(f"{k:<16}{base[k]:>8.3f}{best[k]:>8.3f}{best[k] - base[k]:>+9.3f}")
''')

md(r'''
## 10. Export
''' + P(r"""Merges the best adapter into the base weights, checks the merged model gives the same vectors,
saves it to `artifacts/models/<run_name>/model/`, writes an encoder config for the project's
`index-taxonomy` / `eval-retrieval`, and optionally pushes the merged model to a private Hub repo.""", r"""Loads the best weights by `select_metric` (already saved in `artifacts/models/<run_name>/model/`
during training), adds the tokenizer, writes an encoder config for the project's
`index-taxonomy` / `eval-retrieval`, and optionally pushes the model to a private Hub repo.""") + r'''
''')

code(r'''
''' + P(r"""best_adapter = BEST_DIR if BEST_DIR.exists() else latest_checkpoint()
adapted = PeftModel.from_pretrained(load_base(), best_adapter).to(DEVICE)
merged = PeftModel.from_pretrained(load_base(), best_adapter).merge_and_unload().to(DEVICE)

_check = [r["title"] for r in val_rows[:16]] + CAT_TEXTS[:16]
a = encode(adapted, _check, CFG["query_prefix"]).float()
m_ = encode(merged, _check, CFG["query_prefix"]).float()
cos = (a * m_).sum(-1).min().item()
print(f"merged vs adapter: min cosine {cos:.6f}")
assert cos > MATCH_MIN_COS, "merged model differs from the adapter model"
del adapted

merged.save_pretrained(MODEL_DIR, safe_serialization=True)  # overwrites in place (no Drive trash)
tokenizer.save_pretrained(MODEL_DIR)
size = sum(f.stat().st_size for f in MODEL_DIR.rglob("*") if f.is_file()) / 1e9
print(f"saved merged model -> {MODEL_DIR} ({size:.2f} GB)")""", r"""if "optimizer" in globals():
    del optimizer  # its state is ~2x the weights; free that memory before loading the final model
if DEVICE.type == "cuda":
    torch.cuda.empty_cache()

src = BEST_DIR if (BEST_DIR / "config.json").exists() else latest_checkpoint()
merged = AutoModel.from_pretrained(src, dtype=torch.float32).to(DEVICE)  # the final model (same name as the LoRA notebook)
merged.eval()
if src != MODEL_DIR:
    merged.save_pretrained(MODEL_DIR, safe_serialization=True)
tokenizer.save_pretrained(MODEL_DIR)
size = sum(f.stat().st_size for f in MODEL_DIR.rglob("*") if f.is_file()) / 1e9
print(f"final model: best {CFG['select_metric']} at step {state.get('best_step')} -> {MODEL_DIR} ({size:.2f} GB)")""") + r'''

model_ref = str(MODEL_DIR.relative_to(OUT_ROOT)) if MODEL_DIR.is_relative_to(OUT_ROOT) else str(MODEL_DIR)
if CFG["push_to_hub"]:
    merged.push_to_hub(CFG["push_to_hub"], private=True)
    tokenizer.push_to_hub(CFG["push_to_hub"], private=True)
    model_ref = CFG["push_to_hub"]
    print(f"pushed -> https://huggingface.co/{CFG['push_to_hub']} (private)")

encoder_cfg = {
    "table": f"{CFG['table_prefix']}-{CFG['run_name']}",
    "encoder": {
        "model": model_ref,
        "pooling": "last",
        "normalize": True,
        "query_prefix": CFG["query_prefix"],
        "passage_prefix": CFG["passage_prefix"],
        "max_length": CFG["max_length"],
        "batch_size": 32,
        "device": "auto",
    },
}
enc_path = RUN_DIR / f"encoder_{CFG['run_name']}.yaml"
enc_path.write_text(
    f"# Fine-tuned encoder from notebooks/''' + P(r"""finetune_lora.ipynb""", r"""finetune_full.ipynb""") + r''' (run {CFG['run_name']}, best step "
    f"{state.get('best_step')}).\n# Copy to configs/ in the project, then:\n"
    f"#   uv run rbc index-taxonomy --config configs/{enc_path.name}\n"
    f"#   uv run rbc eval-retrieval --config configs/{enc_path.name}"
    + (" --translated   # trained on English titles\n" if CFG["title_field"] == "title_en" else "\n")
    + yaml.safe_dump(encoder_cfg, sort_keys=False, allow_unicode=True, width=1000)
)
(RUN_DIR / "summary.json").write_text(json.dumps(
    {"config": CFG, "best_step": state.get("best_step"), "best": state.get("best"),
     "baseline": state.get("baseline"), "model": model_ref}, indent=1))
print(f"wrote {enc_path}")
''')

md("## 11. Try it\nTop-5 categories for a few titles with the " + P("merged", "final") + " model.")

code(r'''
titles = ["Orthopedic Memory Foam Dog Bed", "acer aspire e1 522 65208g1tmnkk specificaties", "Men's Merino Wool Hiking Socks"]
_cats = encode(merged, CAT_TEXTS, CFG["passage_prefix"])
_q = encode(merged, titles, CFG["query_prefix"])
_top = (_q @ _cats.T).topk(5, dim=1)
for t, scores, idxs in zip(titles, _top.values.tolist(), _top.indices.tolist()):
    print(t)
    for score, j in zip(scores, idxs):
        print(f"  {score:.3f}  [{TAX.ids[j]}] {CAT_TEXTS[j]}")
''')


md(r'''
## 12. Colab: flush Drive before closing
Drive uploads in the background, so a file can look saved in Colab before it has reached
Drive. Run this before ending the session to make sure everything is written. (Training
doesn't need it; checkpoints are flushed as they go, and resuming uses the last complete one.)
''')

code(r'''
if USE_DRIVE:
    from google.colab import drive
    drive.flush_and_unmount()
    print("Drive flushed and unmounted (re-run the Colab cell to mount it again)")
else:
    print("not using Drive: nothing to do")
''')


def build(out: Path) -> None:
    cells = []
    for kind, src in CELLS:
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
    build(Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / NB_NAME)
