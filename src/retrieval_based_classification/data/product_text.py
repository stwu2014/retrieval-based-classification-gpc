"""What text represents a product: its title, or its title plus (a cleaned, capped) description.

Two modes, used by the embedder's queries and the reranker's pairs:

- ``"title"``: the title alone (every run so far).
- ``"title_desc"``: ``"Title: <title>\\nDescription: <description>"``; the description is
  cleaned (HTML tags and entities, URLs, whitespace) and cut to ``max_desc_chars`` at a word
  boundary. Shopify descriptions have a median of ~500 characters (p90 ~1.8k, ~7% empty);
  a product without one gets ``"Title: <title>"``.

The title-and-description mode goes with its own instructions, which say the input has a
description: ``encoders.QWEN3_QUERY_PREFIX_TITLE_DESC`` (embedding queries) and
``reranker.INSTRUCTION_TITLE_DESC`` (reranker). With ``--translated`` evaluations only the
title is translated; descriptions stay in their original language.
"""

from __future__ import annotations

import html
import re

TEXT_MODES = ("title", "title_desc")
DEFAULT_DESC_CHARS = 500

_TAG = re.compile(r"<[^>]{0,500}>")
_URL = re.compile(r"https?://\S+|www\.\S+")
_SPACE = re.compile(r"\s+")


def check_mode(mode: str) -> str:
    if mode not in TEXT_MODES:
        raise ValueError(f"text mode must be one of {TEXT_MODES}, got {mode!r}")
    return mode


def clean_description(text: str | None, max_chars: int = DEFAULT_DESC_CHARS) -> str:
    """Plain text: tags and URLs removed, entities decoded, whitespace collapsed, then cut
    to ``max_chars`` at the last word boundary (with "..."). Empty for a missing description."""
    if not text:
        return ""
    t = _SPACE.sub(" ", _URL.sub(" ", _TAG.sub(" ", html.unescape(str(text))))).strip()
    if max_chars and len(t) > max_chars:
        cut = t[:max_chars]
        space = cut.rfind(" ")
        t = (cut[:space] if space > max_chars // 2 else cut).rstrip(" ,;:-") + "..."
    return t


def product_text(title: str, description: str | None = None, mode: str = "title",
                 max_desc_chars: int = DEFAULT_DESC_CHARS) -> str:
    """The text embedded / reranked for one product in ``mode``."""
    if check_mode(mode) == "title":
        return title
    desc = clean_description(description, max_desc_chars)
    return f"Title: {title}" + (f"\nDescription: {desc}" if desc else "")


def run_suffix(mode: str, table: str = "") -> str:
    """Results-folder suffix for a text mode: ``-desc`` for title + description, so those runs
    never overwrite title-only ones (left out if the table name already says "desc")."""
    return "-desc" if check_mode(mode) == "title_desc" and "desc" not in table else ""
