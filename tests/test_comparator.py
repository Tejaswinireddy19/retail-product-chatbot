import pytest


def _pick(search, *names):
    return [search.get_by_name(n) for n in names]


def test_table_contains_prices_specs_features_and_warranty(search, comparator):
    a, b = _pick(search, "Samsung Galaxy Prime S 256GB", "Google Pixel-class Pro XL 256GB")
    table = comparator.build_table([a, b])
    assert list(table.columns) == [a.name, b.name]
    for row in ("Brand", "Price", "Warranty", "Features", "RAM", "Camera"):
        assert row in table.index


def test_differing_rows_detected(search, comparator):
    a, b = _pick(search, "Samsung Galaxy Prime S 256GB", "Google Pixel-class Pro XL 256GB")
    table = comparator.build_table([a, b])
    diff = comparator.differing_rows(table)
    assert "Price" in diff and "Brand" in diff and "Category" not in diff


def test_compare_three_products(search, comparator):
    products = _pick(search, "Samsung Galaxy Prime S 256GB", "Google Pixel-class Pro XL 256GB", "OnePlus Titan 12R")
    assert comparator.build_table(products).shape[1] == 3


def test_needs_at_least_two_products(search, comparator):
    with pytest.raises(ValueError):
        comparator.build_table(_pick(search, "OnePlus Titan 12R"))
    with pytest.raises(ValueError):
        comparator.compare([])


def test_summary_states_cheapest_and_difference(search, comparator):
    a, b = _pick(search, "Samsung Galaxy Prime S 256GB", "Google Pixel-class Pro XL 256GB")
    summary = " ".join(comparator.summarize([a, b]))
    assert a.name in summary and "cheapest" in summary and "45,000" in summary


def test_warranty_difference_reported(search, comparator):
    a, b = _pick(search, "Lenovo ThinkPad Business E14", "Acer Aspire Lite 15")
    assert "longest warranty" in " ".join(comparator.summarize([a, b]))


def test_best_match_picks_product_meeting_requirement(search, comparator):
    gaming, office = _pick(search, "Asus TUF Gaming F15", "Asus VivoBook Go 14")
    winner, why = comparator.best_match([office, gaming], "gaming")
    assert winner.name == gaming.name and "gaming" in why


def test_best_match_without_requirements_gives_no_winner(search, comparator):
    a, b = _pick(search, "Samsung Galaxy Prime S 256GB", "OnePlus Titan 12R")
    winner, why = comparator.best_match([a, b], "")
    assert winner is None and "lowest priced" in why


def test_best_match_when_nothing_matches(search, comparator):
    a, b = _pick(search, "Samsung Galaxy Prime S 256GB", "OnePlus Titan 12R")
    winner, why = comparator.best_match([a, b], "submarine periscope")
    assert winner is None and "None of the selected products" in why


def test_compare_one_call_api(search, comparator):
    a, b = _pick(search, "Asus TUF Gaming F15", "Asus VivoBook Go 14")
    result = comparator.compare([a, b], "gaming")
    assert result.winner.name == a.name and result.summary and not result.table.empty


def test_duplicate_names_get_unique_columns(search, comparator):
    a = search.get_by_name("OnePlus Titan 12R")
    assert len(set(comparator.build_table([a, a]).columns)) == 2
