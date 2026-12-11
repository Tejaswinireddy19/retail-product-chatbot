"""External product search (products that are NOT in the local catalogue).

Data source: Tavily Search API (https://tavily.com).
* Free tier: limited monthly searches (about 1,000 at the time of writing - check their site).
* Needs an API key in the TAVILY_API_KEY environment variable.

What this can and cannot do (honest limitations)
------------------------------------------------
* It searches the open web through Tavily; it does NOT cover "every product in the world".
  Obscure, brand-new or regional products may return nothing useful.
* Descriptions / specs come from page snippets, so they can be incomplete or out of date.
* A price is shown ONLY when it is found on a page from the TRUSTED_PRICE_DOMAINS list
  (major retailers and manufacturers). Everything else is shown with "price not verified".
* Every result carries its source URL so you can check it yourself.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, List, Optional
from urllib.parse import urlparse

from models.product import ExternalProduct

# Prices are only extracted from these domains (retailers + official manufacturer sites).
TRUSTED_PRICE_DOMAINS = (
    "amazon.in", "amazon.com", "flipkart.com", "croma.com", "reliancedigital.in",
    "vijaysales.com", "samsung.com", "apple.com", "mi.com", "oneplus.in", "oneplus.com",
    "dell.com", "hp.com", "lenovo.com", "asus.com", "acer.com", "sony.co.in", "sony.com",
    "jbl.com", "bose.com", "store.google.com", "gsmarena.com", "nothing.tech",
)

_PRICE_RE = re.compile(
    r"(?:₹|rs\.?|inr|\$|usd|€)\s?\d[\d,]*(?:\.\d{1,2})?", re.IGNORECASE
)


class ExternalSearchError(Exception):
    """Base class; the message is safe to show to the user."""


class MissingAPIKeyError(ExternalSearchError):
    pass


class RateLimitError(ExternalSearchError):
    pass


@dataclass
class ExternalSearchResult:
    products: List[ExternalProduct] = field(default_factory=list)
    summary: str = ""                  # short AI answer from Tavily (if provided), treat as unverified
    error: str = ""                    # friendly message when something went wrong
    query: str = ""

    @property
    def ok(self) -> bool:
        return not self.error and bool(self.products)


class ExternalProductSearch:
    def __init__(self, api_key: str = "", client: Any = None, max_retries: int = 1,
                 retry_delay: float = 1.0):
        """`client` can be injected in tests so no real network call is made."""
        self._api_key = api_key
        self._client = client
        self._max_retries = max_retries
        self._retry_delay = retry_delay

    @property
    def available(self) -> bool:
        return self._client is not None or (bool(self._api_key) and "your_" not in self._api_key)

    # ------------------------------------------------------------------ client
    def _get_client(self):
        if self._client is not None:
            return self._client
        if not self.available:
            raise MissingAPIKeyError(
                "External search is not configured. Add TAVILY_API_KEY to your .env file "
                "(free key at https://app.tavily.com) and restart the app."
            )
        try:
            from tavily import TavilyClient
        except ImportError as exc:  # pragma: no cover
            raise ExternalSearchError("The 'tavily-python' package is not installed. Run: pip install tavily-python") from exc
        self._client = TavilyClient(api_key=self._api_key)
        return self._client

    # ------------------------------------------------------------------ search
    def search(self, query: str, max_results: int = 5) -> ExternalSearchResult:
        """Never raises: problems are returned as a friendly `error` string."""
        result = ExternalSearchResult(query=query)
        if not query or not query.strip():
            result.error = "Please enter a product name to search for."
            return result
        try:
            raw = self._call_with_retry(f"{query.strip()} specifications price review", max_results)
        except ExternalSearchError as exc:
            result.error = str(exc)
            return result
        except Exception as exc:  # network down, unexpected API change, etc.
            result.error = self._friendly_error(exc)
            return result

        result.summary = (raw.get("answer") or "").strip() if isinstance(raw, dict) else ""
        items = raw.get("results", []) if isinstance(raw, dict) else []
        for item in items:
            product = self._to_product(item)
            if product:
                result.products.append(product)
        if not result.products:
            result.error = ("No web results were found for this product, so its details cannot be verified. "
                            "Try the full product name and brand.")
        return result

    def _call_with_retry(self, query: str, max_results: int) -> dict:
        client = self._get_client()
        last_exc: Optional[Exception] = None
        for attempt in range(self._max_retries + 1):
            try:
                return client.search(query=query, search_depth="basic",
                                     max_results=max_results, include_answer=True)
            except Exception as exc:
                last_exc = exc
                kind = self._classify(exc)
                if kind == "rate_limit":
                    raise RateLimitError(self._friendly_error(exc)) from exc
                if kind in ("auth", "bad_request"):
                    raise ExternalSearchError(self._friendly_error(exc)) from exc
                if attempt < self._max_retries:
                    time.sleep(self._retry_delay * (attempt + 1))
        assert last_exc is not None
        raise ExternalSearchError(self._friendly_error(last_exc)) from last_exc

    @staticmethod
    def _classify(exc: Exception) -> str:
        label = f"{type(exc).__name__} {exc}".lower()
        if "usagelimit" in label or "rate" in label and "limit" in label or "429" in label or "quota" in label:
            return "rate_limit"
        if "invalidapikey" in label or "unauthorized" in label or "401" in label or "403" in label or "forbidden" in label:
            return "auth"
        if "badrequest" in label or "400" in label:
            return "bad_request"
        return "transient"

    def _friendly_error(self, exc: Exception) -> str:
        kind = self._classify(exc)
        if kind == "rate_limit":
            return ("The web search limit has been reached (rate limit or free-tier quota). "
                    "Please wait a while and try again, or check your Tavily usage dashboard.")
        if kind == "auth":
            return "The Tavily API key was rejected. Check TAVILY_API_KEY in your .env file."
        if kind == "bad_request":
            return "The search request was not accepted. Try rephrasing the product name."
        return ("Web search is temporarily unavailable (network or service problem). "
                "Showing local catalogue information only.")

    # ----------------------------------------------------------------- parsing
    @staticmethod
    def domain_of(url: str) -> str:
        host = urlparse(url or "").netloc.lower()
        return host[4:] if host.startswith("www.") else host

    @classmethod
    def is_trusted(cls, url: str) -> bool:
        host = cls.domain_of(url)
        return any(host == d or host.endswith("." + d) for d in TRUSTED_PRICE_DOMAINS)

    @classmethod
    def _to_product(cls, item: dict) -> Optional[ExternalProduct]:
        url = (item.get("url") or "").strip()
        title = (item.get("title") or "").strip()
        content = " ".join((item.get("content") or "").split())
        if not url or not (title or content):
            return None
        price_text = None
        if cls.is_trusted(url):
            m = _PRICE_RE.search(content) or _PRICE_RE.search(title)
            if m:
                price_text = f"{m.group(0).strip()} (as stated on {cls.domain_of(url)})"
        snippet = content[:500] + ("..." if len(content) > 500 else "")
        return ExternalProduct(name=title or cls.domain_of(url), source_url=url,
                               snippet=snippet, price_text=price_text,
                               source_title=cls.domain_of(url))
