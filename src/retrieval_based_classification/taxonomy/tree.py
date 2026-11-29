"""Parse and format the Google Product Taxonomy (taxonomy-with-ids.en-US.txt)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

SEP = " > "
_LINE = re.compile(r"^(\d+) - (.+)$")


@dataclass
class Category:
    id: int
    path: tuple[str, ...]  # ("Apparel & Accessories", "Clothing", "Shirts & Tops")
    children: list[Category] = field(default_factory=list, repr=False)

    @property
    def name(self) -> str:
        return self.path[-1]

    @property
    def depth(self) -> int:
        return len(self.path) - 1  # top-level categories have depth 0

    @property
    def is_leaf(self) -> bool:
        return not self.children


def parse_taxonomy(path: str | Path) -> list[Category]:
    """Parse the raw file into a tree. Returns top-level categories in file order.

    Children are attached to their parent by path, not by line order, so the tree is
    correct even if the file isn't sorted.
    """
    by_path: dict[tuple[str, ...], Category] = {}

    for lineno, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):  # blank lines and the version header
            continue
        m = _LINE.match(line)
        if not m:
            raise ValueError(f"line {lineno}: unexpected format: {raw!r}")

        cat_path = tuple(m.group(2).split(SEP))
        if cat_path in by_path:
            raise ValueError(f"line {lineno}: duplicate category path: {m.group(2)!r}")
        by_path[cat_path] = Category(id=int(m.group(1)), path=cat_path)

    roots: list[Category] = []
    for cat_path, cat in by_path.items():
        if len(cat_path) == 1:
            roots.append(cat)
            continue
        parent = by_path.get(cat_path[:-1])
        if parent is None:
            raise ValueError(f"missing parent for {SEP.join(cat_path)!r}")
        parent.children.append(cat)

    return roots


def iter_tree(roots: list[Category]):
    """Depth-first, parent before children."""
    stack = list(reversed(roots))
    while stack:
        cat = stack.pop()
        yield cat
        stack.extend(reversed(cat.children))


class TaxonomyIndex:
    """Lookup of categories by full path, for mapping external labels onto the taxonomy."""

    def __init__(self, roots: list[Category]):
        self.by_path: dict[tuple[str, ...], Category] = {c.path: c for c in iter_tree(roots)}

    def resolve(self, label: str | tuple[str, ...]) -> tuple[Category | None, int]:
        """Map a path label to its deepest ancestor-or-self that exists in the taxonomy.

        Returns ``(category, levels_dropped)``: ``levels_dropped`` is 0 for an exact match
        and counts trailing segments removed otherwise. If not even the top-level segment
        is in the taxonomy, returns ``(None, len(path))``.

        Only full prefixes are matched, so a renamed or moved intermediate category
        falls back to the last ancestor above it rather than being guessed.
        """
        path = tuple(label.split(SEP)) if isinstance(label, str) else tuple(label)
        for k in range(len(path), 0, -1):
            cat = self.by_path.get(path[:k])
            if cat is not None:
                return cat, len(path) - k
        return None, len(path)


def format_tree(
    roots: list[Category],
    max_depth: int | None = None,
    indent: str = "  ",
    header: str = "TAXONOMY:",
) -> str:
    """Render as an indented tree. `*` marks leaf categories (no subcategories).

    max_depth=0 shows only top-level categories, 1 adds their children, etc.
    A category cut off by max_depth is not starred, since it still has subcategories.
    """
    lines = [header] if header else []
    for cat in iter_tree(roots):
        if max_depth is not None and cat.depth > max_depth:
            continue
        star = "*" if cat.is_leaf else ""
        lines.append(f"{indent * cat.depth}[{cat.id}]{star} {cat.name}")
    return "\n".join(lines) + "\n"


def format_l1_summary(roots: list[Category], header: str = "TOP-LEVEL CATEGORIES:") -> str:
    """One line per top-level category, enriched with its direct children (L2):

        [536] Home & Garden: Bathroom Accessories; Decor; Kitchen & Dining; ...

    About 1k tokens for the full GPC, versus ~47k for the full tree.
    """
    lines = [header] if header else []
    lines += [f"[{cat.id}] {enriched_text(cat)}" for cat in roots]
    return "\n".join(lines) + "\n"


def enriched_text(cat: Category) -> str:
    """A category's full path followed by its direct children's names:
    "Home & Garden: Bathroom Accessories; Decor; ...". Just the path for a leaf.
    Children are joined with "; " because some names contain commas."""
    path = SEP.join(cat.path)
    return f"{path}: " + "; ".join(c.name for c in cat.children) if cat.children else path
