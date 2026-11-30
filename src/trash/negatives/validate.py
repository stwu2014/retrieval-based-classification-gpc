"""Check generated negatives against the taxonomy structure.

The model is told the rules, but nothing guarantees it follows them, so every negative is
re-checked here and anything that breaks a rule we can verify is dropped:

- the ID exists in the taxonomy
- it isn't the label, an ancestor of the label, or a descendant of it
- it has the structural relation its type claims (s / c / x)
- it hasn't already appeared earlier in the row
- at most ``per_type`` are kept per type

Rule 1 (the negative is actually wrong for the product) can't be checked structurally.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

from ..taxonomy import Category, iter_tree
from .prompt import NEG_TYPES


class TaxonomyLookup:
    def __init__(self, roots: list[Category]):
        self.by_id: dict[int, Category] = {c.id: c for c in iter_tree(roots)}

    def __contains__(self, cat_id: int) -> bool:
        return cat_id in self.by_id

    def relation_ok(self, neg_type: str, label: Category, neg: Category) -> bool:
        """Whether ``neg`` stands in the ``neg_type`` relation to ``label``.

        For a top-level label, siblings are the other top-level categories (both have no
        parent) and no cousin can exist: everything else under its root is a descendant.
        """
        same_root = neg.path[0] == label.path[0]
        same_parent = neg.path[:-1] == label.path[:-1]
        if neg_type == "s":
            return same_parent
        if neg_type == "c":
            return same_root and not same_parent
        if neg_type == "x":
            return not same_root
        raise ValueError(f"unknown negative type {neg_type!r}")


def is_lineage(label: Category, other: Category) -> bool:
    """True if ``other`` is the label, an ancestor of it, or a descendant of it."""
    n = min(len(label.path), len(other.path))
    return label.path[:n] == other.path[:n]


def validate_negatives(
    label_id: int,
    neg: Mapping[str, Sequence],
    lookup: TaxonomyLookup,
    per_type: int = 3,
) -> tuple[dict[str, list[int]], Counter]:
    """Return ``(clean, issues)``.

    ``clean`` maps each type to its valid IDs in the model's order (hardest first), capped
    at ``per_type``. ``issues`` counts what was dropped and why, plus ``short_<type>`` when
    a type ends up with fewer than ``per_type`` (which rule 6 allows).
    """
    label = lookup.by_id[label_id]
    clean: dict[str, list[int]] = {t: [] for t in NEG_TYPES}
    issues: Counter = Counter()
    seen: set[int] = set()

    for t in NEG_TYPES:
        for raw in neg.get(t) or []:
            if not isinstance(raw, int) or isinstance(raw, bool):
                issues["not_int"] += 1
                continue
            if raw not in lookup:
                issues["unknown_id"] += 1
                continue
            if raw in seen:
                issues["duplicate"] += 1
                continue
            cat = lookup.by_id[raw]
            if is_lineage(label, cat):
                issues["lineage"] += 1
                continue
            if not lookup.relation_ok(t, label, cat):
                issues[f"wrong_type_{t}"] += 1
                continue
            if len(clean[t]) >= per_type:
                issues["extra"] += 1
                continue
            seen.add(raw)
            clean[t].append(raw)
        if len(clean[t]) < per_type:
            issues[f"short_{t}"] += 1

    return clean, issues
