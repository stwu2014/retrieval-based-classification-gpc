"""Embedder (contrastive) fine-tuning task for ``training.loop``: titles vs category paths
with InfoNCE over each batch's unique candidate categories. Ported from
notebooks/trash/build_finetune_notebooks.py (same taxonomy relations, hard-negative slots and
fill rules, ancestor negatives, hierarchy masking, batch order, per-batch seeds and
validation metrics).

Per batch: every title's positive is its gold category; candidates are the batch's golds +
each title's hard negatives (LLM s/c/x picks, filled from the taxonomy) + the gold's
ancestors for exactly labelled rows. Lineage candidates that may also be correct are masked
per title (``mask_hierarchy``). Validation embeds all categories with the current weights and
ranks them for held-out titles (exact search), scored like ``evaluation.retrieval``.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from ...data.product_text import DEFAULT_DESC_CHARS, check_mode, product_text
from ...taxonomy import SEP, iter_tree, parse_taxonomy
from .common import autocast_for, fetch


@dataclass(frozen=True)
class EmbedTaskConfig:
    negatives_file: str = "data/processed/negatives/train_negatives_en.jsonl"
    title_field: str = "title_en"            # "title_en" (English) | "title" (original)
    taxonomy_file: str = "data/raw/google_product_taxonomy.txt"
    hf_data_repo: str | None = None          # download the negatives / taxonomy from this dataset repo if missing
    hf_data_path: str = "negatives/train_negatives_en.jsonl"
    hf_taxonomy_path: str = "taxonomy/google_product_taxonomy.txt"
    text: str = "title"                      # "title" | "title_desc" (rows need the description_field)
    description_field: str = "description"   # "description_en" (English, *_negatives_desc_en.jsonl) | "description"
    desc_chars: int = DEFAULT_DESC_CHARS
    # Hard negatives
    strategy: str = "llm"                    # "llm" | "random" (random s/c/x from the tree) | "none" (in-batch only)
    types: tuple[str, ...] = ("s", "c", "x") # s = sibling, c = cousin, x = cross-branch
    n_hard: int | str = 3                    # hard negatives per title, or "all" = every valid LLM pick
    pick: str = "random"                     # which LLM pick fills a slot: "random" | "first" (the hardest)
    fill: tuple[str, ...] = ("other_types", "taxonomy")
    mask_hierarchy: bool | str = "descendants"   # "descendants" | True (ancestors + descendants) | False
    ancestor_negatives: int = 1              # the gold's parent (1), + grandparent (2), ... for exact labels
    max_per_category_per_epoch: int | None = None
    # Batches and loss
    batch_size: int = 64
    temperature: float = 0.05
    # Validation
    val_fraction: float = 0.05
    seed: int = 0
    limit: int | None = None
    val_limit: int | None = None
    eval_batch_size: int = 256

    def __post_init__(self):
        check_mode(self.text)
        if self.mask_hierarchy not in (True, False, "descendants"):
            raise ValueError('mask_hierarchy must be True, False or "descendants"')
        if self.strategy not in ("llm", "random", "none"):
            raise ValueError(f"unknown strategy {self.strategy!r}")
        if self.n_hard == "all" and self.strategy != "llm":
            raise ValueError('n_hard="all" only works with strategy="llm"')


class Taxonomy:
    """Category relations used for negatives and masking (same rules as the generation job:
    s = same parent, c = same top-level branch but another parent, x = another branch)."""

    def __init__(self, path: str | Path):
        self.path_of = {c.id: c.path for c in iter_tree(parse_taxonomy(path))}
        self.ids = sorted(self.path_of)
        self.id_of = {p: i for i, p in self.path_of.items()}
        self.text = {i: SEP.join(p) for i, p in self.path_of.items()}
        self.by_parent: dict[tuple, list[int]] = defaultdict(list)
        self.by_root: dict[str, list[int]] = defaultdict(list)
        for i in self.ids:
            p = self.path_of[i]
            self.by_parent[p[:-1]].append(i)
            self.by_root[p[0]].append(i)
        self._pools: dict[tuple[int, str], list[int]] = {}

    def related(self, a: int, b: int) -> bool:
        """a == b, or one is an ancestor of the other."""
        pa, pb = self.path_of[a], self.path_of[b]
        n = min(len(pa), len(pb))
        return pa[:n] == pb[:n]

    def is_descendant(self, c: int, of: int) -> bool:
        pc, po = self.path_of[c], self.path_of[of]
        return len(pc) > len(po) and pc[: len(po)] == po

    def ancestors(self, i: int, levels: int) -> list[int]:
        """Up to ``levels`` ancestors of ``i``, nearest first."""
        p = self.path_of[i]
        return [self.id_of[p[:k]] for k in range(len(p) - 1, max(0, len(p) - 1 - levels), -1)]

    def pool(self, gold: int, neg_type: str) -> list[int]:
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


def shared_levels(a: tuple, b: tuple) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


class EmbedTask:
    KS = (1, 5, 10)

    def __init__(self, cfg: EmbedTaskConfig, root: str | Path | None = None):
        self.cfg = cfg
        self.tax = Taxonomy(fetch(cfg.taxonomy_file, root, cfg.hf_data_repo, cfg.hf_taxonomy_path))
        rows, self.dropped = self._load(fetch(cfg.negatives_file, root, cfg.hf_data_repo, cfg.hf_data_path))
        order = list(range(len(rows)))
        random.Random(cfg.seed).shuffle(order)
        n_val = max(1, round(len(rows) * cfg.val_fraction))
        self.val_rows = [rows[i] for i in order[:n_val]]
        self.train_rows = [rows[i] for i in order[n_val:]]
        if cfg.limit:
            self.train_rows = self.train_rows[: cfg.limit]
        if cfg.val_limit:
            self.val_rows = self.val_rows[: cfg.val_limit]
        if len(self.train_rows) < 2 or not self.val_rows:
            raise ValueError("not enough usable rows for training and validation")
        self.sources: Counter = Counter()  # where hard negatives came from, since the last log line
        self.progress = True  # validation progress bars (Run.train sets it)

    def _load(self, path: Path) -> tuple[list[dict], Counter]:
        cfg, tax, rows, dropped, has_desc = self.cfg, self.tax, [], Counter(), False
        need_levels = cfg.mask_hierarchy == "descendants" or cfg.ancestor_negatives
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    dropped["bad_json"] += 1
                    continue
                if cfg.title_field not in r:
                    raise KeyError(f"{path.name} has no {cfg.title_field!r} field (English titles: "
                                   "train_negatives_en.jsonl from notebooks/llm_translate.ipynb section 5, or title_field='title')")
                if need_levels and "levels_dropped" not in r:
                    raise KeyError(f"{path.name} has no 'levels_dropped' field (needed for one-sided masking / "
                                   "ancestor negatives): rebuild it in notebooks/llm_translate.ipynb (section 5), or set "
                                   "mask_hierarchy=True and ancestor_negatives=0")
                title, gold = (r.get(cfg.title_field) or "").strip(), r.get("label_id")
                if not title:
                    dropped["empty_title"] += 1
                    continue
                if gold not in tax.path_of:
                    dropped["unknown_label"] += 1
                    continue
                neg = {t: [n for n in (r.get("neg") or {}).get(t, []) if n in tax.path_of and not tax.related(gold, n)]
                       for t in ("s", "c", "x")}
                has_desc |= cfg.description_field in r
                rows.append({"row_id": r["row_id"],
                             "title": product_text(title, r.get(cfg.description_field), cfg.text, cfg.desc_chars),
                             "gold": gold, "neg": neg, "exact": r.get("levels_dropped") == 0})
        if cfg.text == "title_desc" and rows and not has_desc:
            raise ValueError(f"{path.name} has no {cfg.description_field!r} field: use *_negatives_desc_en.jsonl "
                             "(notebooks/llm_translate_desc.ipynb section 5) for text='title_desc'")
        return rows, dropped

    def summary(self) -> str:
        return (f"{len(self.train_rows) + len(self.val_rows):,} usable rows (dropped {dict(self.dropped) or 'none'}); "
                f"train {len(self.train_rows):,} | val {len(self.val_rows):,} | "
                f"{sum(r['exact'] for r in self.train_rows):,} train rows with an exact GPC label")

    # --- Negatives and batches ------------------------------------------------------------

    def sample_hard(self, row: dict, rng: random.Random) -> list[int]:
        cfg, tax, sources = self.cfg, self.tax, self.sources
        strategy, types, gold = cfg.strategy, list(cfg.types), row["gold"]
        if strategy == "none":
            return []
        if cfg.n_hard == "all":
            picks = list(dict.fromkeys(n for t in types for n in row["neg"][t]))
            sources["llm"] += len(picks)
            return picks
        take = (lambda xs: xs[0]) if cfg.pick == "first" else rng.choice
        slots = [types[i % len(types)] for i in range(cfg.n_hard)]
        used, out = {gold}, []
        for t in slots:
            choice, source = None, None
            if strategy == "llm":
                cands = [n for n in row["neg"][t] if n not in used]
                if cands:
                    choice, source = take(cands), "llm"
                elif "other_types" in cfg.fill and len(types) > 1:
                    cands = [n for tt in types if tt != t for n in row["neg"][tt] if n not in used]
                    if cands:
                        choice, source = take(cands), "llm_other_type"
            if choice is None and (strategy == "random" or "taxonomy" in cfg.fill):
                pool = tax.pool(gold, t)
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

    def batches(self, epoch: int) -> list[list[dict]]:
        """Shuffled batches for an epoch (same seed and epoch -> same batches)."""
        idx = list(range(len(self.train_rows)))
        random.Random(self.cfg.seed * 100_003 + epoch).shuffle(idx)
        cap = self.cfg.max_per_category_per_epoch
        if cap:
            seen, kept = Counter(), []
            for i in idx:
                g = self.train_rows[i]["gold"]
                if seen[g] < cap:
                    seen[g] += 1
                    kept.append(i)
            idx = kept
        bs = self.cfg.batch_size
        batches = [[self.train_rows[i] for i in idx[s : s + bs]] for s in range(0, len(idx), bs)]
        return [b for b in batches if len(b) > 1]  # a 1-row batch has no in-batch negatives

    def build_batch(self, batch: list[dict], epoch: int, index: int) -> dict:
        """Titles, unique candidate categories, target per title and the lineage mask."""
        cfg, tax = self.cfg, self.tax
        rng = random.Random(hash((cfg.seed, epoch, index)))  # ints only: same in every process
        golds = [r["gold"] for r in batch]
        hard = [self.sample_hard(r, rng) for r in batch]
        anc = [tax.ancestors(r["gold"], cfg.ancestor_negatives) if r["exact"] else [] for r in batch]
        self.sources["ancestor"] += sum(len(a) for a in anc)
        cand_ids = list(dict.fromkeys(golds + [n for hs in hard for n in hs] + [a for As in anc for a in As]))
        pos = {c: j for j, c in enumerate(cand_ids)}
        mask = torch.zeros(len(batch), len(cand_ids), dtype=torch.bool)
        if cfg.mask_hierarchy:
            for i, (r, g) in enumerate(zip(batch, golds)):
                one_sided = cfg.mask_hierarchy == "descendants" and r["exact"]
                for j, c in enumerate(cand_ids):
                    if c == g or not tax.related(g, c):
                        continue
                    if not one_sided or tax.is_descendant(c, g):  # one-sided: ancestors stay as negatives
                        mask[i, j] = True
        return {"titles": [r["title"] for r in batch], "cand_ids": cand_ids,
                "cand_texts": [tax.text[c] for c in cand_ids],
                "targets": torch.tensor([pos[g] for g in golds]), "mask": mask,
                "n_hard": sum(len(h) for h in hard), "n_anc": sum(len(a) for a in anc)}

    # --- Task interface -------------------------------------------------------------------

    def loss(self, model, batch: list[dict], epoch: int, index: int) -> tuple[torch.Tensor, dict]:
        b = self.build_batch(batch, epoch, index)
        with autocast_for(model.device):
            q = model.queries(b["titles"])
            p = model.passages(b["cand_texts"])
        scores = (q.float() @ p.float().T / self.cfg.temperature).masked_fill(b["mask"].to(q.device), float("-inf"))
        loss = F.cross_entropy(scores, b["targets"].to(q.device))
        return loss, {"candidates_per_batch": len(b["cand_ids"]), "hard_per_title": b["n_hard"] / len(batch)}

    def log_fields(self) -> dict:
        """Hard-negative source shares since the last call (added to train log lines)."""
        total = sum(self.sources.values()) or 1
        out = {f"src_{k}": v / total for k, v in self.sources.items()}
        self.sources.clear()
        return out

    @torch.no_grad()
    def encode(self, model, texts: list[str], prefix: str, desc: str = "validate") -> torch.Tensor:
        """Inference embeddings (N, D) on the model's device, batched by length (eval mode)."""
        was_training = model.training
        model.eval()
        bs = self.cfg.eval_batch_size
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        out = [None] * len(texts)
        starts = range(0, len(texts), bs)
        try:
            with autocast_for(model.device):
                for s in tqdm(starts, desc=desc, leave=False, disable=not self.progress or len(starts) < 2):
                    idx = order[s : s + bs]
                    vecs = model.embed([texts[i] for i in idx], prefix).float()
                    for k, i in enumerate(idx):
                        out[i] = vecs[k]
        finally:
            model.train(was_training)
        return torch.stack(out)

    def validate(self, model) -> dict:
        """Embed every category and the validation titles with the current weights, rank
        exactly, and score like ``evaluation.retrieval`` (acc@1, recall@k, mrr@10, level-wise
        acc@1, hier_f1@1, top-1 relation shares)."""
        tax, ks = self.tax, self.KS
        cats = self.encode(model, [tax.text[i] for i in tax.ids], model.cfg.passage_prefix, "validate: categories")
        queries = self.encode(model, [r["title"] for r in self.val_rows], model.cfg.query_prefix, "validate: titles")
        top = (queries @ cats.T).topk(max(ks), dim=1).indices.cpu()
        ranked = torch.tensor(tax.ids)[top].tolist()

        n = len(self.val_rows)
        hits, levels, rel = Counter(), Counter(), Counter()
        rr = 0.0
        shared = pred_len = gold_len = 0
        for row, preds in zip(self.val_rows, ranked):
            gold = row["gold"]
            rank = preds.index(gold) + 1 if gold in preds else None
            for k in ks:
                hits[k] += rank is not None and rank <= k
            rr += 1 / rank if rank else 0.0
            gp, tp = tax.path_of[gold], tax.path_of[preds[0]]
            for lv in (1, 2, 3):
                mm = min(lv, len(gp))
                levels[lv] += tp[:mm] == gp[:mm]
            s = shared_levels(tp, gp)
            shared, pred_len, gold_len = shared + s, pred_len + len(tp), gold_len + len(gp)
            rel["exact" if tp == gp else "ancestor" if gp[: len(tp)] == tp
                else "descendant" if tp[: len(gp)] == gp else "other"] += 1
        hp, hr = shared / pred_len, shared / gold_len
        out = {"acc@1": hits[1] / n, **{f"recall@{k}": hits[k] / n for k in ks if k > 1}, f"mrr@{max(ks)}": rr / n}
        out |= {f"level{lv}_acc@1": levels[lv] / n for lv in (1, 2, 3)}
        out["hier_f1@1"] = 2 * hp * hr / (hp + hr) if hp + hr else 0.0
        out |= {f"top1_{k}": rel[k] / n for k in ("exact", "ancestor", "descendant", "other")}
        return out

    def check_texts(self, n: int = 16) -> list[str]:
        """A few titles and category paths, for export's match checks."""
        return [r["title"] for r in self.val_rows[:n]] + [self.tax.text[i] for i in self.tax.ids[:n]]
