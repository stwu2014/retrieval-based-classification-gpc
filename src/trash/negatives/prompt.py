"""Prompt for hard-negative generation."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path

from ..paths import DATA_PROCESSED
from ..taxonomy import Category, iter_tree

# Written by `rbc format-taxonomy` (full depth).
TAXONOMY_TREE = DATA_PROCESSED / "taxonomy_tree.txt"
_TREE_ID = re.compile(r"^\s*\[(\d+)\]", re.MULTILINE)

# Written as a str.format template: {taxonomy} is filled in, {{ }} render as literal braces.
SYSTEM_PROMPT_TEMPLATE = """You generate hard negative categories for training a product-to-category retrieval model on the Google Product Taxonomy (GPT).

For each product you receive a title and its correct category (the label). Return 9 negative categories: 3 of each type below, chosen from the taxonomy. A negative is a category that is clearly wrong for the product but that a weak classifier might plausibly confuse with the label.

NEGATIVE TYPES

"s" - siblings: categories with the same immediate parent as the label.
"c" - cousins: categories under the same top-level category as the label, but with a different immediate parent. Prefer ones at a similar depth to the label.
"x" - cross-branch: categories under a different top-level category than the label that could be confused with the product because of shared wording, materials, function, audience or use. Example: for "Orthopedic Memory Foam Dog Bed" labelled under Animals & Pet Supplies, "Home & Garden > Linens & Bedding > Bedding" is a good "x".

RULES

1. Every negative must be clearly incorrect for this specific product. If a category is arguably correct, or a reasonable merchant might file the product there, do not use it. Pick a different one.
2. Never use the label itself, any ancestor of the label, or any descendant of the label.
3. Use only IDs that appear in the taxonomy below. Never invent or guess an ID.
4. Order each list by difficulty, hardest first. The hardest negative is the one most likely to be wrongly chosen for this product.
5. No duplicate IDs within a row.
6. If fewer than 3 valid categories exist for a type (for example, the label has only one sibling), return only the valid ones. Do not fill the list with categories of another type.
7. Base choices on the product title, not just the label. Two products with the same label can have different hardest negatives.

INPUT FORMAT

The user message contains one JSON object per line:
{{"i": <row index>, "title": <product title>, "label_id": <id>, "label_path": <full path of label>}}

OUTPUT FORMAT

Return only JSON, with exactly one entry per input row, in the same order, using the same "i":
{{"rows": [{{"i": 0, "neg": {{"s": [id, id, id], "c": [id, id, id], "x": [id, id, id]}}}}]}}

TAXONOMY (indented tree, two spaces per level. Each line is "[id] name"; a category's full path is its name joined to its ancestors' names with " > ". * marks a leaf category, one with no subcategories)

{taxonomy}"""

NEG_TYPES = ("s", "c", "x")

_ID_LIST = {"type": "array", "items": {"type": "integer"}}

# Structured output: guarantees parseable JSON of this shape. List lengths and ID validity
# can't be expressed in the schema, so validate.py checks those.
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "rows": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "i": {"type": "integer"},
                    "neg": {
                        "type": "object",
                        "properties": {t: _ID_LIST for t in NEG_TYPES},
                        "required": list(NEG_TYPES),
                        "additionalProperties": False,
                    },
                },
                "required": ["i", "neg"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["rows"],
    "additionalProperties": False,
}


def load_taxonomy_tree(path: str | Path = TAXONOMY_TREE) -> str:
    """Read the tree written by ``rbc format-taxonomy``, without its "TAXONOMY:" header
    (the prompt has its own heading)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if lines and lines[0].strip() == "TAXONOMY:":
        lines = lines[1:]
    return "\n".join(lines)


def check_tree_matches(tree: str, roots: list[Category]) -> None:
    """Fail if the tree doesn't list exactly the taxonomy's categories.

    Validation uses the raw taxonomy, so a stale tree, or one written with --max-depth,
    would offer the model IDs that get rejected (or hide valid ones).
    """
    tree_ids = [int(m.group(1)) for m in _TREE_ID.finditer(tree)]
    tax_ids = {c.id for c in iter_tree(roots)}
    if len(tree_ids) != len(set(tree_ids)) or set(tree_ids) != tax_ids:
        missing, extra = tax_ids - set(tree_ids), set(tree_ids) - tax_ids
        raise ValueError(
            f"taxonomy tree doesn't match the taxonomy ({len(missing)} missing, {len(extra)} extra, "
            f"{len(tree_ids) - len(set(tree_ids))} duplicated); regenerate it with `rbc format-taxonomy`"
        )


def build_system_prompt(tree: str) -> str:
    """``tree``: taxonomy tree text, from ``load_taxonomy_tree``."""
    return SYSTEM_PROMPT_TEMPLATE.format(taxonomy=tree)


def build_user_message(rows: Iterable[dict]) -> str:
    """rows: dicts with i, title, label_id, label_path. One JSON object per line."""
    keys = ("i", "title", "label_id", "label_path")
    return "\n".join(json.dumps({k: r[k] for k in keys}, ensure_ascii=False) for r in rows)
