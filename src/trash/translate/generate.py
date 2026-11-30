"""Translate product titles into English with regular (synchronous) OpenAI calls.

Works like the other LLM job (negatives/): calls run ``concurrency`` at a
time, each result is validated and appended as soon as it arrives, Ctrl-C cancels calls
not yet started and saves the ones in flight, and re-running skips titles already done.

Two differences:

- **Each distinct title is translated once.** Titles from all ``datasets`` are
  de-duplicated by their exact (stripped) text, so the train and test sets share
  one translation table.
- **Dynamic batches.** A call holds up to ``max_rows_per_request`` titles *or*
  ``max_chars_per_request`` characters of titles, whichever comes first, so long titles
  make smaller calls. A call that fails in a way a smaller call could fix (output cut off
  at ``max_output_tokens``, unparseable JSON, a refusal) is split in half and both halves
  are sent again in the same run, down to ``min_rows_per_request``. Rows an otherwise good
  call left out or got wrong are sent again in a new call. Each row is retried at most
  ``max_attempts`` times per run; whatever is still missing is retried by the next run.

Files in ``out_dir`` (default ``data/processed/translations/``):

- ``titles_en.jsonl``: one validated row per distinct title (append-only)
- ``titles_raw.jsonl``: raw model output per call, for auditing
- ``titles_en.csv``: ``title, lang, title_en`` (``title_en`` = the title itself when it
  was already English or had nothing to translate), rewritten by ``export_csv``
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl
import yaml

from ..negatives.generate import iter_jsonl, repair_jsonl_tail
from ..paths import CONFIGS_DIR, DATA_PROCESSED
from .prompt import SYSTEM_PROMPT, TEXT_FORMAT, build_user_message

TRANSLATE_CONFIG = CONFIGS_DIR / "translate.yaml"
TRANSLATE_DIR = DATA_PROCESSED / "translations"
DATASETS = ("shopify_train", "shopify_test")
NO_TRANSLATION = ("en", "xx")  # English, or nothing to translate
_LANG = re.compile(r"^[a-z]{2,3}$")
# Failures a smaller call can fix: split the call. Others (bad request, API errors after
# the SDK's own retries) are left for the next run.
SPLITTABLE = ("max_tokens", "bad_json", "no_text", "refusal", "incomplete")


@dataclass(frozen=True)
class TranslateConfig:
    model: str
    max_output_tokens: int
    max_rows_per_request: int
    max_chars_per_request: int
    concurrency: int
    min_rows_per_request: int = 1
    max_attempts: int = 3
    datasets: tuple[str, ...] = DATASETS
    reasoning_effort: str | None = None
    prompt_cache_key: str | None = None
    store: bool = False

    def __post_init__(self):
        if not self.model:
            raise ValueError("set `model` in configs/translate.yaml")
        if not 1 <= self.min_rows_per_request <= self.max_rows_per_request:
            raise ValueError("need 1 <= min_rows_per_request <= max_rows_per_request")
        if self.max_chars_per_request < 1 or self.concurrency < 1 or self.max_attempts < 1:
            raise ValueError("max_chars_per_request, concurrency and max_attempts must be positive")
        unknown = set(self.datasets) - set(DATASETS)
        if unknown:
            raise ValueError(f"unknown datasets {sorted(unknown)}; choose from {DATASETS}")

    @classmethod
    def from_yaml(cls, path: str | Path = TRANSLATE_CONFIG) -> TranslateConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if "datasets" in raw:
            raw["datasets"] = tuple(raw["datasets"])
        return cls(**raw)

    def make_client(self, client=None):
        """The same OpenAI client as the other jobs, with this job's output schema.
        ``client`` is only for building requests offline (preview) or tests."""
        from ..negatives.openai_client import OpenAINegativesClient

        return OpenAINegativesClient(
            model=self.model,
            max_output_tokens=self.max_output_tokens,
            reasoning_effort=self.reasoning_effort,
            prompt_cache_key=self.prompt_cache_key,
            store=self.store,
            client=client,
            text_format=TEXT_FORMAT,
        )


# --- Inputs -------------------------------------------------------------------------


def title_key(title: str) -> str:
    """Stable ID of a title's exact text."""
    return hashlib.sha1(title.encode("utf-8")).hexdigest()[:16]


def load_titles(datasets: Sequence[str] = DATASETS, processed_dir: Path = DATA_PROCESSED) -> pl.DataFrame:
    """Distinct titles over ``datasets`` (cleaned exactly like the evaluation sets):
    ``key, title, n`` (rows using it), sorted by key. Missing dataset files are skipped."""
    from ..evaluate import load_eval_set

    frames = []
    for name in datasets:
        try:
            frames.append(load_eval_set(name, processed_dir).select("title"))
        except FileNotFoundError:
            continue
    if not frames:
        raise FileNotFoundError(f"none of {list(datasets)} found under {processed_dir}")
    titles = pl.concat(frames).group_by("title").agg(pl.len().alias("n"))
    return titles.with_columns(pl.col("title").map_elements(title_key, return_dtype=pl.String).alias("key")).select(
        "key", "title", "n"
    ).sort("key")


def paths_for(out_dir: Path) -> dict[str, Path]:
    return {
        "translated": out_dir / "titles_en.jsonl",
        "raw": out_dir / "titles_raw.jsonl",
        "csv": out_dir / "titles_en.csv",
    }


def done_keys(translated_path: Path) -> set[str]:
    return {row["key"] for row in iter_jsonl(translated_path) if "key" in row}


def select_rows(
    datasets: Sequence[str] = DATASETS,
    out_dir: Path = TRANSLATE_DIR,
    processed_dir: Path = DATA_PROCESSED,
    limit: int | None = None,
    seed: int = 0,
) -> list[dict]:
    """Titles not translated yet, as ``{"key", "title"}``. ``limit`` takes a seeded sample."""
    done = done_keys(paths_for(out_dir)["translated"])
    rows = [r for r in load_titles(datasets, processed_dir).select("key", "title").to_dicts() if r["key"] not in done]
    if limit is not None and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    return rows


def pack_rows(rows: Sequence[dict], max_rows: int, max_chars: int) -> list[list[dict]]:
    """Dynamic batches: consecutive rows until ``max_rows`` titles or ``max_chars``
    characters of titles. A title longer than ``max_chars`` gets a call to itself."""
    groups: list[list[dict]] = []
    cur: list[dict] = []
    chars = 0
    for r in rows:
        n = len(r["title"])
        if cur and (len(cur) >= max_rows or chars + n > max_chars):
            groups.append(cur)
            cur, chars = [], 0
        cur.append(r)
        chars += n
    if cur:
        groups.append(cur)
    return groups


def user_message_for(group: list[dict]) -> str:
    """The titles of one call, numbered 0..n-1 as "i"."""
    return build_user_message({**r, "i": i} for i, r in enumerate(group))


# --- Results ------------------------------------------------------------------------


def rows_from_payload(payload: dict, rows: list[dict]) -> tuple[list[dict], list[dict], Counter]:
    """Validate one call's output: ``(accepted rows, rows to retry, issues)``.

    A row is retried if it's missing, has an invalid language code, or is non-English
    with an empty or implausibly long translation. English / no-language rows are stored
    with ``en = ""`` whatever the model sent.
    """
    by_i: dict[int, dict] = {}
    issues: Counter = Counter()
    for entry in payload.get("rows", []):
        i = entry.get("i")
        if not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < len(rows):
            issues["bad_index"] += 1
        elif i in by_i:
            issues["repeated_index"] += 1
        else:
            by_i[i] = entry

    ok, retry = [], []
    for i, row in enumerate(rows):
        entry = by_i.get(i)
        if entry is None:
            issues["missing_row"] += 1
            retry.append(row)
            continue
        lang = str(entry.get("lang", "")).strip().lower()
        en = str(entry.get("en", "")).strip()
        if not _LANG.match(lang):
            issues["bad_lang"] += 1
            retry.append(row)
            continue
        if lang in NO_TRANSLATION:
            if en:
                issues["english_not_empty"] += 1  # harmless; dropped
            ok.append({**row, "lang": lang, "en": ""})
            continue
        if not en:
            issues["missing_translation"] += 1
            retry.append(row)
        elif len(en) > 3 * len(row["title"]) + 40:
            issues["too_long"] += 1  # a description or an explanation, not a title
            retry.append(row)
        else:
            ok.append({**row, "lang": lang, "en": en})
    return ok, retry, issues


def halves(group: list[dict]) -> list[list[dict]]:
    mid = len(group) // 2
    return [group[:mid], group[mid:]]


# --- Run ----------------------------------------------------------------------------


@dataclass
class _Call:
    rows: list[dict]
    attempt: int = 1
    kind: str = "first"  # first | split | retry
    extra: dict = field(default_factory=dict)


def run(
    cfg: TranslateConfig,
    out_dir: Path = TRANSLATE_DIR,
    processed_dir: Path = DATA_PROCESSED,
    limit: int | None = None,
    seed: int = 0,
    client=None,
    on_progress: Callable[[dict], None] | None = None,
) -> dict:
    """Translate every title that isn't translated yet. Returns a summary of the run.

    ``client``: anything with ``label(system_prompt, user_message) -> LabelResult``;
    defaults to the OpenAI client from ``cfg``. ``on_progress`` gets a dict of counters
    after each call. Ctrl-C stops cleanly (see module doc); the summary then has
    ``interrupted: True``. Re-run to continue.
    """
    p = paths_for(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for key in ("translated", "raw"):
        repair_jsonl_tail(p[key])
    rows = select_rows(cfg.datasets, out_dir, processed_dir, limit, seed)
    client = client or cfg.make_client()

    summary: Counter = Counter(rows_to_do=len(rows), rows_written=0)
    usage: Counter = Counter()
    issues: Counter = Counter()
    langs: Counter = Counter()
    pending: dict = {}  # future -> _Call
    stopping = False

    with p["translated"].open("a", encoding="utf-8") as tr_f, p["raw"].open("a", encoding="utf-8") as raw_f, \
            ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:

        def submit(call: _Call) -> None:
            if stopping or not call.rows:
                return
            summary[f"calls_{call.kind}"] += 1
            pending[pool.submit(client.label, SYSTEM_PROMPT, user_message_for(call.rows))] = call

        def resend(rows_: list[dict], attempt: int, split: bool) -> None:
            """Split a failed call in half (always smaller, so it ends at min_rows), or send
            rows a good call left out again (at most max_attempts times)."""
            if split:
                if len(rows_) <= cfg.min_rows_per_request:
                    summary["rows_left_for_next_run"] += len(rows_)
                    return
                for part in halves(rows_):
                    submit(_Call(part, attempt, "split"))
            elif attempt >= cfg.max_attempts:
                summary["rows_left_for_next_run"] += len(rows_)
            else:
                for part in pack_rows(rows_, cfg.max_rows_per_request, cfg.max_chars_per_request):
                    submit(_Call(part, attempt + 1, "retry"))

        def save(future, call: _Call) -> None:
            result = future.result()
            usage.update(result.usage)
            raw_f.write(json.dumps({"keys": [r["key"] for r in call.rows], "model": cfg.model, "attempt": call.attempt,
                                    "kind": call.kind, "failure": result.failure, "finish_reason": result.finish_reason,
                                    "usage": result.usage, "text": result.text}, ensure_ascii=False) + "\n")
            if result.failure:
                kind = result.failure.split(":")[0]
                summary[f"failed_{kind}"] += 1
                if kind.startswith(SPLITTABLE):
                    resend(call.rows, call.attempt, split=True)
                else:
                    summary["rows_left_for_next_run"] += len(call.rows)
            else:
                ok, retry, call_issues = rows_from_payload(result.payload, call.rows)
                issues.update(call_issues)
                langs.update(r["lang"] for r in ok)
                # One write per call, so a kill can cut at most this call's last line.
                tr_f.write("".join(json.dumps({**r, "model": cfg.model}, ensure_ascii=False) + "\n" for r in ok))
                summary["rows_written"] += len(ok)
                resend(retry, call.attempt, split=False)
            tr_f.flush()
            raw_f.flush()
            if on_progress:
                on_progress({"calls_done": summary["calls_done"], "calls_queued": len(pending),
                             "rows_written": summary["rows_written"], "rows_to_do": len(rows)})

        for g in pack_rows(rows, cfg.max_rows_per_request, cfg.max_chars_per_request):
            submit(_Call(g))
        try:
            while pending:
                done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
                for future in done:
                    call = pending.pop(future)
                    summary["calls_done"] += 1
                    save(future, call)
        except KeyboardInterrupt:
            summary["interrupted"] = True
            stopping = True
            for future in list(pending):
                if future.cancel():  # only succeeds for calls that haven't started
                    pending.pop(future)
            while pending:  # save what's in flight; no new calls
                done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
                for future in done:
                    summary["calls_done"] += 1
                    save(future, pending.pop(future))

    summary["rows_remaining"] = len(select_rows(cfg.datasets, out_dir, processed_dir))
    return {"summary": dict(summary), "usage": dict(usage), "issues": dict(issues),
            "languages": dict(langs.most_common())}


# --- After a run --------------------------------------------------------------------


def load_translations(translated_path: Path) -> pl.DataFrame:
    """One row per translated title: ``key, title, lang, en, model``."""
    rows = list(iter_jsonl(translated_path))
    cols = ["key", "title", "lang", "en", "model"]
    if not rows:
        return pl.DataFrame(schema={c: pl.String for c in cols})
    return pl.DataFrame(rows).select(cols).unique("key", keep="last").sort("key")


def export_csv(out_dir: Path = TRANSLATE_DIR) -> Path:
    """Write ``titles_en.csv``: ``title, lang, title_en`` (``title_en`` falls back to
    the title when nothing was translated)."""
    p = paths_for(out_dir)
    df = load_translations(p["translated"]).with_columns(
        pl.when(pl.col("en") == "").then(pl.col("title")).otherwise(pl.col("en")).alias("title_en")
    )
    df.select("title", "lang", "title_en").write_csv(p["csv"])
    return p["csv"]


def translation_map(out_dir: Path = TRANSLATE_DIR) -> dict[str, str]:
    """``{original title: English title}`` for every translated title (identity for
    English / no-language titles). Titles not translated yet are absent."""
    df = load_translations(paths_for(out_dir)["translated"])
    return {t: (en or t) for t, en in zip(df["title"].to_list(), df["en"].to_list())}


def language_stats(out_dir: Path = TRANSLATE_DIR) -> dict[str, int]:
    """Distinct titles per language code, most common first."""
    df = load_translations(paths_for(out_dir)["translated"])
    return dict(Counter(df["lang"].to_list()).most_common())


# --- English titles for the contrastive data ----------------------------------------


def translate_negatives(
    neg_path: Path, out_path: Path, out_dir: Path = TRANSLATE_DIR, levels_dropped: dict[int, int] | None = None
) -> dict:
    """Copy a hard-negatives file (``{split}_negatives.jsonl``) with fields added per row:
    ``title_en`` (the English title; the original when it was English, had nothing to
    translate, or has no translation yet), ``lang`` (None when there's no translation) and,
    with ``levels_dropped`` (``{row_id: n}``, from ``evaluate.load_levels_dropped``),
    ``levels_dropped``: how many levels the Shopify label was cut back to reach GPC (None if
    unknown). Fine-tuning uses it to only penalise ancestors of exact labels.

    Rows are joined on the exact title text, like ``eval-retrieval --translated``. Row
    order and every other field are kept. Written to a temp file and renamed, so a failed
    run never leaves a half-written ``out_path``. Returns counts and a few missing titles.
    """
    df = load_translations(paths_for(out_dir)["translated"])
    if df.height == 0:
        raise FileNotFoundError(f"no translations in {out_dir}; run `rbc translate-run` first")
    table = {t: (lang, en or t) for t, lang, en in zip(df["title"].to_list(), df["lang"].to_list(),
                                                       df["en"].to_list())}
    counts: Counter = Counter()
    missing: list[str] = []
    tmp = out_path.with_name(out_path.name + ".tmp")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with neg_path.open(encoding="utf-8") as src, tmp.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            title = row.get("title") or ""
            hit = table.get(title) or table.get(title.strip())
            if hit is None:
                lang, en = None, title
                counts["missing"] += 1
                if len(missing) < 5:
                    missing.append(title)
            else:
                lang, en = hit
                counts["translated" if en != title else "kept"] += 1
            counts["rows"] += 1
            extra = {"title_en": en, "lang": lang}
            if levels_dropped is not None:
                extra["levels_dropped"] = levels_dropped.get(row.get("row_id"))
                counts["levels_dropped_known"] += extra["levels_dropped"] is not None
            dst.write(json.dumps({**row, **extra}, ensure_ascii=False) + "\n")
    tmp.replace(out_path)
    return {**counts, "missing_examples": missing}
