import pytest

from utils.helpers import extract_price_constraints


def test_search_by_name(search):
    results = search.search("OnePlus Titan")
    assert results and results[0].name == "OnePlus Titan 12R"


def test_search_by_brand(search):
    results = search.by_brand("Samsung")
    assert results and all(p.brand == "Samsung" for p in results)


def test_search_by_category(search):
    results = search.by_category("Laptops")
    assert len(results) >= 20 and all(p.category == "Laptops" for p in results)


def test_search_by_specification(search):
    results = search.search("RTX 4060")
    assert results and all("rtx 4060" in " ".join(f"{v}" for v in p.specifications.values()).lower() for p in results)


def test_search_requires_all_keywords(search):
    results = search.search("amoled 120hz samsung")
    assert results and all(p.brand == "Samsung" for p in results)


def test_none_valued_spec_is_not_a_match(search):
    # "Noise Cancellation: None" must not count as having noise cancellation
    results = search.search("noise cancellation", category="Headphones")
    assert results
    for p in results:
        assert p.specifications.get("Noise Cancellation", "").lower() != "none"


def test_unknown_product_returns_empty(search):
    assert search.search("zzzxqv flurbo 9000") == []


def test_price_filter_below(search):
    results = search.search("", category="Smartphones", max_price=15000)
    assert results and all(p.price <= 15000 for p in results)


def test_price_filter_above(search):
    results = search.search("", category="Laptops", min_price=150000)
    assert results and all(p.price >= 150000 for p in results)


def test_price_filter_within_budget(search):
    results = search.search("", category="Tablets", min_price=20000, max_price=40000)
    assert results and all(20000 <= p.price <= 40000 for p in results)


def test_filter_by_price_helper(search):
    everything = search.all_products()
    kept = search.filter_by_price(everything, max_price=1000)
    assert all(p.price <= 1000 for p in kept)


def test_sort_by_price(search):
    asc = search.sort_by_price(search.by_category("Headphones"))
    desc = search.sort_by_price(search.by_category("Headphones"), ascending=False)
    assert [p.price for p in asc] == sorted(p.price for p in asc)
    assert desc[0].price == max(p.price for p in desc)


def test_cheapest_overall_and_in_category(search):
    overall = search.cheapest()[0]
    assert overall.price == min(p.price for p in search.all_products())
    laptop = search.cheapest(category="Laptops")[0]
    assert laptop.category == "Laptops" and laptop.price == min(p.price for p in search.by_category("Laptops"))


def test_smart_search_understands_sentence(search):
    results = search.smart_search("Samsung phones under 20000")
    assert results
    assert all(p.brand == "Samsung" and p.category == "Smartphones" and p.price <= 20000 for p in results)


def test_smart_search_cheapest(search):
    parsed = search.parse_query("cheapest laptop")
    assert parsed.category == "Laptops" and parsed.wants_cheapest
    assert search.smart_search("cheapest laptop")[0].price == min(p.price for p in search.by_category("Laptops"))


def test_brand_noise_vs_noise_cancellation(search):
    parsed = search.parse_query("headphones with noise cancellation")
    assert parsed.brand is None


def test_find_mentioned_products(search):
    found = search.find_mentioned("compare Galaxy Prime S 256GB and Pixel-class Pro XL 256GB")
    assert {p.name for p in found} == {"Samsung Galaxy Prime S 256GB", "Google Pixel-class Pro XL 256GB"}


def test_find_mentioned_ignores_ambiguous_partial_name(search):
    assert search.find_mentioned("compare galaxy tab and pixel") == []


def test_new_product_is_searchable_without_code_changes(db, search):
    from models.product import Product
    db.add_product(Product("Zephyr Quantum X1", "Zephyr", "Smartphones", 9999, {"RAM": "4GB"}, ["5G"], 12, "A test phone"))
    assert search.search("zephyr")[0].name == "Zephyr Quantum X1"
    assert search.find_mentioned("tell me about zephyr quantum x1")[0].name == "Zephyr Quantum X1"


@pytest.mark.parametrize("text,expected", [
    ("phones under 20000", (None, 20000)),
    ("laptops above 50k", (50000, None)),
    ("between 10000 and 25000", (10000, 25000)),
    ("budget of 30k", (None, 30000)),
    ("under ₹ 25,000", (None, 25000)),
    ("15000-25000", (15000, 25000)),
    ("under 1.5 lakh", (None, 150000)),
    ("no price here", (None, None)),
])
def test_price_parser(text, expected):
    assert extract_price_constraints(text) == expected
