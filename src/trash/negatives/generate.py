"""Generate hard negatives for Shopify products with regular (synchronous) OpenAI calls.

Rows are grouped ``rows_per_request`` at a time; each group is one API call. Calls run
``concurrency`` at a time, and each result is validated and appended to the output as
soon as it arrives. Ctrl-C cancels calls not yet started and saves the ones in flight.
Re-running skips rows already written, which also retries rows that failed (errors,
refusals, truncated or missing output), since those are never written. A file cut off
mid-line by a hard kill is repaired before appending.

Files in ``out_dir`` (default ``data/processed/negatives/``), per split:

- ``{split}_negatives.jsonl``: one validated row per product (the dataset)
- ``{split}_raw.jsonl``: raw model output per call, for auditing
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import yaml

from ..paths import CONFIGS_DIR, DATA_PROCESSED
from ..taxonomy import parse_taxonomy
from .prompt import (
    NEG_TYPES,
    TAXONOMY_TREE,
    build_system_prompt,
    build_user_message,
    check_tree_matches,
    load_taxonomy_tree,
)
from .validate import TaxonomyLookup, validate_negatives

NEGATIVES_CONFIG = CONFIGS_DIR / "negatives.yaml"
NEGATIVES_DIR = DATA_PROCESSED / "negatives"


@dataclass(frozen=True)
class NegativesConfig:
    model: str
    max_output_tokens: int
    rows_per_request: int
    per_type: int
    concurrency: int
    reasoning_effort: str | None = None
    prompt_cache_key: str | None = None
    store: bool = False

    def __post_init__(self):
        if not self.model:
            raise ValueError("set `model` in configs/negatives.yaml")

    @classmethod
    def from_yaml(cls, path: str | Path = NEGATIVES_CONFIG) -> NegativesConfig:
        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))

    def make_client(self):
        from .openai_client import OpenAINegativesClient

        return OpenAINegativesClient(
            model=self.model,
            max_output_tokens=self.max_output_tokens,
            reasoning_effort=self.reasoning_effort,
            prompt_cache_key=self.prompt_cache_key,
            store=self.store,
        )


# --- Inputs -------------------------------------------------------------------------


def load_rows(split: str, processed_dir: Path = DATA_PROCESSED) -> pl.DataFrame:
    """Mapped Shopify rows that have a GPC label (from ``rbc map-shopify-gpc``).

    ``row_id`` is the row's position in ``shopify_{split}_gpc.csv``, so results can be
    joined back to the full product record.
    """
    path = processed_dir / f"shopify_{split}_gpc.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `rbc map-shopify-gpc` first")
    return (
        pl.read_csv(path, columns=["product_title", "gpc_id", "gpc_path"])
        .with_row_index("row_id")
        .filter(pl.col("gpc_id").is_not_null())
        .select(
            pl.col("row_id").cast(pl.Int64),
            pl.col("product_title").alias("title"),
            pl.col("gpc_id").alias("label_id"),
            pl.col("gpc_path").alias("label_path"),
        )
    )


def paths_for(split: str, out_dir: Path) -> dict[str, Path]:
    return {
        "negatives": out_dir / f"{split}_negatives.jsonl",
        "raw": out_dir / f"{split}_raw.jsonl",
    }


def iter_jsonl(path: Path) -> Iterator[dict]:
    """Parsed lines of a JSONL file, skipping blank or unreadable ones (e.g. a line cut
    off when the process was killed mid-write)."""
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def repair_jsonl_tail(path: Path) -> bool:
    """Make sure an append-only JSONL file ends on a complete line before appending.

    A process killed mid-write can leave a partial last line with no newline; the next
    append would then be glued onto it and lost too. A partial tail that is valid JSON
    just gets its newline; anything else is cut off (those rows are simply redone).
    Returns True if the file was changed.
    """
    if not path.exists():
        return False
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return False
    cut = data.rfind(b"\n") + 1
    try:
        json.loads(data[cut:])
    except (json.JSONDecodeError, UnicodeDecodeError):
        with path.open("r+b") as f:
            f.truncate(cut)
        return True
    with path.open("ab") as f:
        f.write(b"\n")
    return True


def done_row_ids(negatives_path: Path) -> set[int]:
    return {row["row_id"] for row in iter_jsonl(negatives_path) if "row_id" in row}


def select_rows(
    split: str,
    out_dir: Path = NEGATIVES_DIR,
    processed_dir: Path = DATA_PROCESSED,
    limit: int | None = None,
    seed: int = 0,
) -> pl.DataFrame:
    """Rows that don't have negatives yet. ``limit`` takes a seeded sample (pilot runs)."""
    done = done_row_ids(paths_for(split, out_dir)["negatives"])
    rows = load_rows(split, processed_dir).filter(~pl.col("row_id").is_in(list(done)))
    if limit is not None and limit < rows.height:
        ids = sorted(random.Random(seed).sample(rows["row_id"].to_list(), limit))
        rows = rows.filter(pl.col("row_id").is_in(ids))
    return rows


def load_system_prompt(taxonomy: Path, tree: Path = TAXONOMY_TREE) -> str:
    """System prompt with ``tree`` (taxonomy_tree.txt) as the taxonomy, after checking the
    tree lists exactly the categories in the raw ``taxonomy`` used for validation."""
    tree_text = load_taxonomy_tree(tree)
    check_tree_matches(tree_text, parse_taxonomy(taxonomy))
    return build_system_prompt(tree_text)


def chunk_rows(rows: pl.DataFrame, size: int) -> list[list[dict]]:
    records = rows.to_dicts()
    return [records[i : i + size] for i in range(0, len(records), size)]


def user_message_for(group: list[dict]) -> str:
    """The rows of one call, numbered 0..n-1 as "i"."""
    return build_user_message({**r, "i": i} for i, r in enumerate(group))


# --- Results ------------------------------------------------------------------------


def rows_from_payload(
    payload: dict,
    rows: list[dict],
    lookup: TaxonomyLookup,
    per_type: int,
) -> tuple[list[dict], Counter]:
    """Validate one call's output. Rows the model skipped are left out (retried later)."""
    by_i: dict[int, dict] = {}
    issues: Counter = Counter()
    for entry in payload.get("rows", []):
        i = entry.get("i")
        if not isinstance(i, int) or not 0 <= i < len(rows):
            issues["bad_index"] += 1
        elif i in by_i:
            issues["repeated_index"] += 1
        else:
            by_i[i] = entry

    out = []
    for i, row in enumerate(rows):
        if i not in by_i:
            issues["missing_row"] += 1
            continue
        clean, row_issues = validate_negatives(row["label_id"], by_i[i]["neg"], lookup, per_type)
        issues.update(row_issues)
        out.append({**row, "neg": clean, "issues": dict(row_issues)})
    return out, issues


# --- Run ----------------------------------------------------------------------------


def run(
    split: str,
    cfg: NegativesConfig,
    taxonomy: Path,
    tree: Path = TAXONOMY_TREE,
    out_dir: Path = NEGATIVES_DIR,
    processed_dir: Path = DATA_PROCESSED,
    limit: int | None = None,
    seed: int = 0,
    client=None,
    on_progress: Callable[[int, int], None] | None = None,
) -> dict:
    """Label every row that doesn't have negatives yet. Returns a summary of the run.

    ``client``: anything with ``label(system_prompt, user_message) -> LabelResult``;
    defaults to the OpenAI client from ``cfg``.

    Ctrl-C stops cleanly: calls not started yet are cancelled, calls already in flight
    are allowed to finish and their results are saved, and the summary has
    ``interrupted: True``. Re-run to continue.
    """
    p = paths_for(split, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in p.values():
        repair_jsonl_tail(path)
    system_prompt = load_system_prompt(taxonomy, tree)
    lookup = TaxonomyLookup(parse_taxonomy(taxonomy))
    groups = chunk_rows(select_rows(split, out_dir, processed_dir, limit, seed), cfg.rows_per_request)
    client = client or cfg.make_client()

    summary: Counter = Counter()
    usage: Counter = Counter()
    issues: Counter = Counter()
    saved: set = set()

    with p["negatives"].open("a", encoding="utf-8") as neg_f, p["raw"].open("a", encoding="utf-8") as raw_f:

        def save(future) -> None:
            # Marked first: if interrupted mid-save, the call is dropped (its rows are
            # redone next run) rather than saved twice.
            saved.add(future)
            group = futures[future]
            result = future.result()
            usage.update(result.usage)
            raw_f.write(
                json.dumps(
                    {
                        "row_ids": [r["row_id"] for r in group],
                        "model": cfg.model,
                        "failure": result.failure,
                        "finish_reason": result.finish_reason,
                        "usage": result.usage,
                        "text": result.text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if result.failure:
                summary[f"calls_{result.failure.split(':')[0]}"] += 1
            else:
                summary["calls_ok"] += 1
                out_rows, call_issues = rows_from_payload(result.payload, group, lookup, cfg.per_type)
                issues.update(call_issues)
                # One write per call, so a kill can cut at most this call's last line.
                neg_f.write("".join(json.dumps({**r, "model": cfg.model}, ensure_ascii=False) + "\n" for r in out_rows))
                summary["rows_written"] += len(out_rows)
            # Flush per call so an interrupted run keeps everything already returned.
            neg_f.flush()
            raw_f.flush()

        pool = ThreadPoolExecutor(max_workers=cfg.concurrency)
        futures = {pool.submit(client.label, system_prompt, user_message_for(g)): g for g in groups}
        try:
            for future in as_completed(futures):
                save(future)
                if on_progress:
                    on_progress(len(saved), len(groups))
        except KeyboardInterrupt:
            summary["interrupted"] = True
            for future in futures:
                future.cancel()  # only succeeds for calls that haven't started
            # Save calls that finished or are still in flight; they're already paid for.
            for future in as_completed([f for f in futures if f not in saved and not f.cancelled()]):
                save(future)
        finally:
            # Also covers unexpected errors: queued calls are dropped instead of running
            # on unattended with nobody saving their results.
            pool.shutdown(wait=True, cancel_futures=True)

    summary["rows_remaining"] = select_rows(split, out_dir, processed_dir).height
    return {"summary": dict(summary), "usage": dict(usage), "issues": dict(issues)}


def negatives_summary(negatives_path: Path, per_type: int = 3) -> dict:
    """How many rows have a full set of each type, for a quick look after a run."""
    full: Counter = Counter()
    n = 0
    for row in iter_jsonl(negatives_path):
        n += 1
        for t in NEG_TYPES:
            full[t] += len(row["neg"][t]) >= per_type
    return {"rows": n, **{f"full_{t}": full[t] for t in NEG_TYPES}}
