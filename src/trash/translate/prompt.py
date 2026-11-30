"""Prompt for translating product titles into English (OpenAI Responses API).

About 40% of Shopify titles aren't English (German, French, Spanish, Italian, Dutch, ...),
and those score ~18 points lower acc@1 against the English taxonomy. This prompt turns
each title into an English product title that keeps brands, models and sizes intact.

Same layout as the other LLM jobs: the static instructions are the first message (a
shared, cacheable prefix) and the batch of titles is the user message. English titles
and titles with no words to translate come back with an empty ``en`` (not copied), so
only real translations cost output tokens.
"""

from __future__ import annotations

import json
from collections.abc import Iterable

SYSTEM_PROMPT = """You translate e-commerce product titles into English. The English titles are matched against the English Google Product Taxonomy by a retrieval model, so the translation must make clear what the product is.

For each title:

1. Identify its language as an ISO 639-1 code ("de", "fr", "it", "es", "nl", ...). Use "en" if it is English, and "xx" if it has no words in any language (only brand names, model numbers, codes or sizes).
2. If the language is "en" or "xx", return "en": "" (empty). Do not copy the title.
3. Otherwise return the English translation in "en":
   - Translate every word that describes the product: its type, material, use, audience and features.
   - Keep brand names, product and model names, model numbers, part numbers, sizes, units and quantities exactly as written.
   - Do not add information that is not in the title, do not explain, and do not guess a category.
   - Keep it about as long as the original. It is a title, not a description.
   - If the title mixes English with another language, translate the non-English parts and keep the English parts as they are.
   - Drop HTML tags such as <br/> and decode entities such as &amp;.
4. Judge the language by the words that describe the product, not by brand names. "Deumidificatore Splendid 02062" is Italian; "Makita GML01SM" is "xx".

INPUT FORMAT

The user message contains one JSON object per line:
{"i": <row index>, "title": <product title>}

OUTPUT FORMAT

Return only JSON, with exactly one entry per input row, in the same order, using the same "i":
{"rows": [{"i": 0, "lang": "de", "en": "Men's merino wool hiking socks"}, {"i": 1, "lang": "en", "en": ""}]}"""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "rows": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"i": {"type": "integer"}, "lang": {"type": "string"}, "en": {"type": "string"}},
                "required": ["i", "lang", "en"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["rows"],
    "additionalProperties": False,
}

TEXT_FORMAT = {"format": {"type": "json_schema", "name": "title_translation", "schema": OUTPUT_SCHEMA, "strict": True}}


def build_user_message(rows: Iterable[dict]) -> str:
    """rows: dicts with i, title. One JSON object per line."""
    return "\n".join(json.dumps({"i": r["i"], "title": r["title"]}, ensure_ascii=False) for r in rows)
