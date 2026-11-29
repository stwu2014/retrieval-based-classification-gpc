from retrieval_based_classification.taxonomy import format_l1_summary, parse_taxonomy

RAW = """# Google_Product_Taxonomy_Version: test
1 - Animals & Pet Supplies
2 - Animals & Pet Supplies > Pet Supplies
3 - Animals & Pet Supplies > Pet Supplies > Dog Supplies
4 - Animals & Pet Supplies > Live Animals
5 - Software
"""


def test_format_l1_summary(tmp_path):
    path = tmp_path / "gpc.txt"
    path.write_text(RAW, encoding="utf-8")
    text = format_l1_summary(parse_taxonomy(path))
    assert text == (
        "TOP-LEVEL CATEGORIES:\n"
        "[1] Animals & Pet Supplies: Pet Supplies; Live Animals\n"  # L2 only, file order
        "[5] Software\n"  # no children -> no colon
    )
    assert format_l1_summary(parse_taxonomy(path), header="").startswith("[1] ")


def test_enriched_text(tmp_path):
    from retrieval_based_classification.taxonomy import enriched_text, iter_tree

    path = tmp_path / "gpc.txt"
    path.write_text(RAW, encoding="utf-8")
    by_id = {c.id: c for c in iter_tree(parse_taxonomy(path))}
    assert enriched_text(by_id[1]) == "Animals & Pet Supplies: Pet Supplies; Live Animals"
    assert enriched_text(by_id[2]) == "Animals & Pet Supplies > Pet Supplies: Dog Supplies"  # full path below L1
    assert enriched_text(by_id[3]) == "Animals & Pet Supplies > Pet Supplies > Dog Supplies"  # leaf: path only
