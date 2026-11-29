"""Reranker fine-tuning task for ``training.loop``: ``data.rerank.build_rerank_data`` groups, listwise +
pointwise loss, in-group validation. Ported from notebooks/trash/build_reranker_notebook.py
(same group loading, negative sampling, batch order, per-batch seeds, loss and metrics).

Each group is one title with its gold category and ~15 negatives (mined by the embedders,
the gold's ancestors, the LLM's s/c/x picks, easy and fill). Per forward pass,
``groups_per_batch`` groups are scored; the loss is cross-entropy of the gold against its
group (listwise: put the gold first among close candidates) plus ``pointwise_weight`` x
yes/no BCE (keeps P(yes) calibrated for blending with the cosine score).
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from ...data.product_text import DEFAULT_DESC_CHARS, check_mode, product_text
from .common import autocast_for, fetch


@dataclass(frozen=True)
class RerankTaskConfig:
    train_file: str = "data/processed/rerank/train_groups.jsonl"   # relative to the project folder, or absolute
    val_file: str = "data/processed/rerank/val_groups.jsonl"
    hf_data_repo: str | None = None          # download the groups from this dataset repo if missing
    hf_train_path: str = "rerank/train_groups.jsonl"
    hf_val_path: str = "rerank/val_groups.jsonl"
    group_size: int = 16                     # gold + up to 15 negatives (sampled if a group has more)
    sources: tuple[str, ...] | None = None   # keep only these negative sources; None = all
    title_field: str = "title_en"            # "title_en" (English) | "title" (original)
    text: str = "title"                      # "title" | "title_desc" (groups need the description_field)
    description_field: str = "description"   # e.g. "description_en" for English descriptions
    desc_chars: int = DEFAULT_DESC_CHARS
    pointwise_weight: float = 0.1            # yes/no BCE next to the listwise loss (0 = listwise only)
    listwise_temperature: float = 1.0
    groups_per_batch: int = 4                # groups per forward pass (x group_size pairs)
    seed: int = 0
    limit: int | None = None                 # use only this many training groups (smoke tests)
    val_limit: int | None = 600              # validation groups scored per eval (None = all)
    eval_batch_size: int = 64                # pairs per forward pass when scoring

    def __post_init__(self):
        check_mode(self.text)
        if self.group_size < 2 or self.groups_per_batch < 1:
            raise ValueError("group_size must be >= 2 and groups_per_batch >= 1")


def is_ancestor(a: str, b: str) -> bool:
    """Path ``a`` is a strict ancestor of path ``b``."""
    return b.startswith(a + " > ")


def short(miner: str) -> str:
    """Metric suffix for a miner table, e.g. ...-1024D-full-llm-en-masking-v1 -> full-llm-en-masking-v1."""
    return miner.split("D-", 1)[-1] if "D-" in miner else miner


class RerankTask:
    def __init__(self, cfg: RerankTaskConfig, root: str | Path | None = None):
        self.cfg = cfg
        self.train_groups, self.dropped_train = self._load(fetch(cfg.train_file, root, cfg.hf_data_repo,
                                                                 cfg.hf_train_path))
        self.val_groups, self.dropped_val = self._load(fetch(cfg.val_file, root, cfg.hf_data_repo, cfg.hf_val_path))
        if cfg.limit:
            self.train_groups = self.train_groups[: cfg.limit]
        if cfg.val_limit:
            self.val_groups = self.val_groups[: cfg.val_limit]
        if not self.train_groups or not self.val_groups:
            raise ValueError("no usable training or validation groups")
        self.miners = list(self.train_groups[0]["gold_rank"])
        self.progress = True  # validation progress bar (Run.train sets it)

    def _load(self, path: Path) -> tuple[list[dict], Counter]:
        cfg, groups, dropped, has_desc = self.cfg, [], Counter(), False
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                g = json.loads(line)
                title = (g.get(cfg.title_field) or "").strip()
                negs = [n for n in g["negatives"] if cfg.sources is None or n["source"] in cfg.sources]
                if not title:
                    dropped["empty_title"] += 1
                elif not negs:
                    dropped["no_negatives"] += 1
                else:
                    has_desc |= cfg.description_field in g
                    groups.append({"title": product_text(title, g.get(cfg.description_field), cfg.text, cfg.desc_chars),
                                   "gold_id": g["gold_id"], "gold_path": g["gold_path"],
                                   "gold_rank": g.get("gold_rank") or {}, "negatives": negs})
        if cfg.text == "title_desc" and groups and not has_desc:
            raise ValueError(f"{path.name} has no {cfg.description_field!r} field: rebuild the groups with descriptions "
                             "for text='title_desc'")
        return groups, dropped

    def summary(self) -> str:
        src = Counter(n["source"] for g in self.train_groups for n in g["negatives"])
        return (f"{len(self.train_groups):,} train groups (dropped {dict(self.dropped_train) or 'none'}), "
                f"{len(self.val_groups):,} validation groups; negatives per group "
                f"{np.mean([len(g['negatives']) for g in self.train_groups]):.1f}; sources {dict(src.most_common())}")

    # --- Task interface -------------------------------------------------------------------

    def group_pairs(self, g: dict, rng: random.Random | None) -> tuple[list[str], list[int]]:
        """Candidate paths (gold first) and ids; ``rng`` samples negatives (training), None keeps all."""
        negs = g["negatives"]
        room = self.cfg.group_size - 1
        if rng is not None and len(negs) > room:
            negs = rng.sample(negs, room)
        return [g["gold_path"]] + [n["path"] for n in negs], [g["gold_id"]] + [n["id"] for n in negs]

    def batches(self, epoch: int) -> list[list[int]]:
        """Group indices per forward pass (same seed and epoch -> same batches, for resuming)."""
        order = list(range(len(self.train_groups)))
        random.Random(self.cfg.seed * 1000 + epoch).shuffle(order)
        n = self.cfg.groups_per_batch
        return [order[s : s + n] for s in range(0, len(order), n)]

    def loss(self, model, batch: list[int], epoch: int, index: int) -> tuple[torch.Tensor, dict]:
        rng = random.Random(f"{self.cfg.seed}-{epoch}-{index}")  # same negatives on resume
        qs, ds, sizes = [], [], []
        for i in batch:
            g = self.train_groups[i]
            docs, _ = self.group_pairs(g, rng)
            qs += [g["title"]] * len(docs)
            ds += docs
            sizes.append(len(docs))
        with autocast_for(model.device):
            s = model.scores(qs, ds)
        s = s.float()
        listwise, pos = [], 0
        labels = torch.zeros_like(s)
        for size in sizes:
            logits = s[pos : pos + size] / self.cfg.listwise_temperature
            listwise.append(torch.logsumexp(logits, 0) - logits[0])  # CE with the gold at index 0
            labels[pos] = 1.0
            pos += size
        lw = torch.stack(listwise).mean()
        pw = F.binary_cross_entropy_with_logits(s, labels) if self.cfg.pointwise_weight else s.new_zeros(())
        loss = lw + self.cfg.pointwise_weight * pw
        return loss, {"listwise": lw.item(), "pointwise": pw.item(), "pairs": len(qs)}

    @torch.no_grad()
    def score(self, model, queries: list[str], documents: list[str]) -> np.ndarray:
        """Scores s = logit(yes) - logit(no) for many pairs, batched by length (eval mode)."""
        was_training = model.training
        model.eval()
        bs = self.cfg.eval_batch_size
        order = sorted(range(len(queries)), key=lambda i: -len(queries[i]) - len(documents[i]))
        out = np.empty(len(queries), dtype=np.float32)
        starts = range(0, len(order), bs)
        try:
            with autocast_for(model.device):
                for s in tqdm(starts, desc="validate", leave=False, disable=not self.progress or len(starts) < 2):
                    idx = order[s : s + bs]
                    out[idx] = model.scores([queries[i] for i in idx],
                                            [documents[i] for i in idx]).float().cpu().numpy()
        finally:
            model.train(was_training)
        return out

    def validate(self, model) -> dict:
        """acc@1 / mrr within each validation group; top1_ancestor (top candidate is the gold's
        ancestor); mean P(yes) for gold and negatives; emb_acc@1_<miner> (the miner's own
        order of the same candidates); err_<source> (which negatives win when it's wrong)."""
        qs, ds, spans = [], [], []
        for g in self.val_groups:
            docs, _ = self.group_pairs(g, None)
            spans.append((len(ds), len(docs)))
            qs += [g["title"]] * len(docs)
            ds += docs
        s = self.score(model, qs, ds)
        n = len(self.val_groups)
        acc = rr = anc = 0.0
        emb_acc = Counter()
        p_gold, p_neg = [], []
        errors = Counter()
        for g, (start, size) in zip(self.val_groups, spans):
            sc = s[start : start + size]
            rank = 1 + int((sc[1:] > sc[0]).sum())
            acc += rank == 1
            rr += 1 / rank
            top = int(sc.argmax())
            if top != 0:
                neg = g["negatives"][top - 1] if top - 1 < len(g["negatives"]) else None
                anc += bool(neg) and is_ancestor(neg["path"], g["gold_path"])
                errors[neg["source"] if neg else "?"] += 1
            for miner in self.miners:
                def r_(x, miner=miner):
                    v = x.get(miner) if isinstance(x, dict) else None
                    return v if v is not None else 10**6
                emb_acc[miner] += all(r_(g["gold_rank"]) < r_(nn["rank"]) for nn in g["negatives"][: size - 1])
            p = 1 / (1 + np.exp(-sc))
            p_gold.append(p[0])
            p_neg.extend(p[1:])
        out = {"acc@1": acc / n, "mrr": rr / n, "top1_ancestor": anc / n,
               "p_yes_gold": float(np.mean(p_gold)), "p_yes_neg": float(np.mean(p_neg))}
        out |= {f"emb_acc@1_{short(m)}": emb_acc[m] / n for m in self.miners}
        total = sum(errors.values()) or 1
        out |= {f"err_{k}": v / total for k, v in errors.items()}
        return out

    def check_pairs(self, n: int = 4) -> tuple[list[str], list[str]]:
        """A few validation (title, candidate) pairs, for export's match checks."""
        qs, ds = [], []
        for g in self.val_groups[:n]:
            docs = self.group_pairs(g, None)[0][:4]
            qs += [g["title"]] * len(docs)
            ds += docs
        return qs, ds
