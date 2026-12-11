from tests.fakes import FakeTavily
from services.external_search import ExternalProductSearch


def test_success_has_sources_and_labels(fake_web):
    result = fake_web.search("Samsung Galaxy S24 Ultra")
    assert result.ok and len(result.products) == 2
    assert all(p.source_url.startswith("https://") for p in result.products)
    assert all(p.source_type == "external" for p in result.products)


def test_price_only_from_trusted_domain(fake_web):
    trusted, untrusted = fake_web.search("galaxy").products
    assert "129,999" in trusted.price_text and "samsung.com" in trusted.price_text
    assert untrusted.price_text is None  # blog price must NOT be shown


def test_is_trusted():
    assert ExternalProductSearch.is_trusted("https://www.amazon.in/dp/x")
    assert ExternalProductSearch.is_trusted("https://shop.samsung.com/x")
    assert not ExternalProductSearch.is_trusted("https://evil-amazon.in.example.com/x")
    assert not ExternalProductSearch.is_trusted("https://blog.example.com")


def test_missing_api_key_gives_friendly_error():
    result = ExternalProductSearch(api_key="").search("iphone")
    assert not result.ok and "TAVILY_API_KEY" in result.error
    assert not ExternalProductSearch(api_key="your_tavily_api_key_here").available


def test_rate_limit_is_reported_not_raised():
    web = ExternalProductSearch(client=FakeTavily(raises=Exception("429 Too Many Requests: usage limit exceeded")))
    result = web.search("iphone")
    assert "limit" in result.error.lower() and not result.products


def test_invalid_key_is_reported():
    web = ExternalProductSearch(client=FakeTavily(raises=Exception("401 Unauthorized: invalid api key")))
    assert "key was rejected" in web.search("iphone").error


def test_transient_error_is_retried_then_reported():
    client = FakeTavily(raises=ConnectionError("network down"))
    web = ExternalProductSearch(client=client, max_retries=2, retry_delay=0)
    result = web.search("iphone")
    assert client.calls == 3 and "temporarily unavailable" in result.error


def test_no_results_means_unverified():
    web = ExternalProductSearch(client=FakeTavily(results=[]))
    result = web.search("nonexistent gadget")
    assert not result.ok and "cannot be verified" in result.error


def test_empty_query():
    assert "enter a product" in ExternalProductSearch(client=FakeTavily()).search("  ").error.lower()


def test_malformed_items_are_skipped():
    web = ExternalProductSearch(client=FakeTavily(results=[{"title": "", "url": "", "content": ""}, {"url": "https://a.com"}]))
    assert not web.search("x").ok
