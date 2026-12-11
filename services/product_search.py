"""Dynamic product search (no product names are hard-coded anywhere).

Everything is discovered from the database: categories, brands and product names
are read at query time, so adding a product to SQLite makes it searchable at once.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from database.db_manager import ProductDatabase
from models.product import Product
from utils.helpers import (
    CATEGORY_SYNONYMS, STOPWORDS, extract_price_constraints, normalize_token,
    product_search_text, spec_text, tokenize,
)


@dataclass
class ParsedQuery:
    """What we understood from a natural-language search sentence."""
    category: Optional[str] = None
    brand: Optional[str] = None
    min_price: Optional[float] = None
    max_price: Optional[float] = None
    keywords: List[str] = field(default_factory=list)
    sort: str = "relevance"  # relevance | price_asc | price_desc
    wants_cheapest: bool = False


class ProductSearch:
    def __init__(self, database: ProductDatabase):
        self._db = database

    # ------------------------------------------------------------------ basics
    def all_products(self) -> List[Product]:
        return self._db.get_all_products()

    def get_by_name(self, name: str) -> Optional[Product]:
        return self._db.get_product_by_name(name)

    def by_brand(self, brand: str) -> List[Product]:
        return self._db.search_products(brand=brand)

    def by_category(self, category: str) -> List[Product]:
        return self._db.search_products(category=category)

    # ----------------------------------------------------------- price filters
    @staticmethod
    def filter_by_price(products: List[Product], min_price: Optional[float] = None,
                        max_price: Optional[float] = None) -> List[Product]:
        return [
            p for p in products
            if (min_price is None or p.price >= min_price)
            and (max_price is None or p.price <= max_price)
        ]

    @staticmethod
    def sort_by_price(products: List[Product], ascending: bool = True) -> List[Product]:
        return sorted(products, key=lambda p: p.price, reverse=not ascending)

    def cheapest(self, category: Optional[str] = None, n: int = 1,
                 products: Optional[List[Product]] = None) -> List[Product]:
        pool = products if products is not None else (
            self.by_category(category) if category else self.all_products())
        return self.sort_by_price(pool)[:n]

    # ------------------------------------------------------------- keyword search
    def search(self, keyword: str = "", category: Optional[str] = None,
               brand: Optional[str] = None, min_price: Optional[float] = None,
               max_price: Optional[float] = None, sort: str = "relevance") -> List[Product]:
        """Ranked keyword search with optional filters.

        Scoring: name/brand matches count most, then category, specs, features,
        and description. Products must match ALL keywords first; if nothing does,
        we relax to products matching ANY keyword.
        """
        pool = self._db.search_products(category=category, brand=brand,
                                        min_price=min_price, max_price=max_price)
        tokens = [normalize_token(t) for t in tokenize(keyword) if t not in STOPWORDS]
        if not tokens:
            return self._order(pool, sort)

        scored = [(self._score(p, tokens), p) for p in pool]
        matching_all = [(s, p) for s, p in scored if self._matches_all(p, tokens)]
        chosen = matching_all or [(s, p) for s, p in scored if s > 0]
        chosen.sort(key=lambda sp: (-sp[0], sp[1].price))
        results = [p for _, p in chosen]
        return results if sort == "relevance" else self._order(results, sort)

    @staticmethod
    def _matches_all(product: Product, tokens: List[str]) -> bool:
        text = product_search_text(product)
        return all(t in text for t in tokens)

    @staticmethod
    def _score(product: Product, tokens: List[str]) -> float:
        fields = [
            (product.name.lower(), 3.0), (product.brand.lower(), 3.0),
            (product.category.lower(), 2.0),
            (spec_text(product).lower(), 1.5),
            (" ".join(product.features).lower(), 1.5), (product.description.lower(), 1.0),
        ]
        return sum(w for t in tokens for text, w in fields if t in text)

    @staticmethod
    def _order(products: List[Product], sort: str) -> List[Product]:
        if sort == "price_asc":
            return sorted(products, key=lambda p: p.price)
        if sort == "price_desc":
            return sorted(products, key=lambda p: p.price, reverse=True)
        return products

    # ---------------------------------------------------- natural-language search
    def parse_query(self, query: str) -> ParsedQuery:
        """Detect category, brand, budget and sorting directly from the sentence."""
        q = query.lower()
        parsed = ParsedQuery()
        parsed.min_price, parsed.max_price = extract_price_constraints(query)

        # category (from DB values + generic synonyms)
        categories = self._db.get_categories()
        cat_by_norm = {normalize_token(c): c for c in categories}
        words = tokenize(q)
        used = set()
        for w in words:
            n = normalize_token(w)
            hit = cat_by_norm.get(n)
            if not hit and n in CATEGORY_SYNONYMS:
                hit = next((c for c in categories if c.lower() == CATEGORY_SYNONYMS[n].lower()), None)
            if hit:
                parsed.category = hit
                used.add(w)
                break

        # brand (from DB values, whole-word match)
        for brand in sorted(self._db.get_brands(), key=len, reverse=True):
            pattern = r"(?<![a-z0-9])" + re.escape(brand.lower()) + r"(?![a-z0-9])"
            m = re.search(pattern, q)
            if not m:
                continue
            # "noise cancellation" is a feature, not the brand "Noise"
            if re.match(r"\s+cancel", q[m.end():]):
                continue
            parsed.brand = brand
            used.update(tokenize(brand))
            break

        # sorting intent
        if re.search(r"\b(cheapest|lowest[- ]priced|lowest price|least expensive|most affordable)\b", q):
            parsed.sort, parsed.wants_cheapest = "price_asc", True
        elif re.search(r"\b(most expensive|highest[- ]priced|highest price|costliest|premium)\b", q):
            parsed.sort = "price_desc"
        elif re.search(r"\b(sort|order)\b.*\b(low|ascending|cheap)", q):
            parsed.sort = "price_asc"
        elif re.search(r"\b(sort|order)\b.*\b(high|descending)", q):
            parsed.sort = "price_desc"

        # leftover keywords (bare numbers belong to the price phrase, units like 16gb stay)
        has_price = parsed.min_price is not None or parsed.max_price is not None
        for w in tokenize(q):
            n = normalize_token(w)
            if w in used or w in STOPWORDS or n in STOPWORDS or n in CATEGORY_SYNONYMS:
                continue
            if n in cat_by_norm:
                continue
            if has_price and re.fullmatch(r"\d[\d,\.]*k?", w):
                continue
            parsed.keywords.append(w)
        return parsed

    def smart_search(self, query: str, limit: Optional[int] = None) -> List[Product]:
        """One call that understands a whole sentence like 'Samsung phones under 20000'."""
        p = self.parse_query(query)
        results = self.search(" ".join(p.keywords), category=p.category, brand=p.brand,
                              min_price=p.min_price, max_price=p.max_price, sort=p.sort)
        return results[:limit] if limit else results

    # ------------------------------------------------- finding named products
    @staticmethod
    def _longest_run(name_seq: List[str], sentence_seq: List[str]) -> List[str]:
        """Longest run of consecutive words shared by a product name and the sentence."""
        best: List[str] = []
        for i in range(len(name_seq)):
            for j in range(len(sentence_seq)):
                k = 0
                while (i + k < len(name_seq) and j + k < len(sentence_seq)
                       and name_seq[i + k] == sentence_seq[j + k]):
                    k += 1
                if k > len(best):
                    best = name_seq[i:i + k]
        return best

    def find_mentioned(self, text: str, max_results: int = 4) -> List[Product]:
        """Find catalogue products whose names appear in a sentence.

        Compares the words of every product name with the words of the sentence, so
        'compare galaxy prime s and pixel pro xl' finds both products without any
        hard-coded names. A partial name (e.g. 'galaxy prime') is accepted only when
        its consecutive words point to exactly one product.
        """
        sentence_seq = [normalize_token(t) for t in tokenize(text)]
        sentence_set = set(sentence_seq)
        products = self.all_products()
        name_seqs = {id(p): [normalize_token(t) for t in tokenize(p.name)] for p in products}

        candidates = []
        for p in products:
            brand_tokens = {normalize_token(t) for t in tokenize(p.brand)}
            seq = name_seqs[id(p)]
            distinct = [t for t in seq if t not in brand_tokens] or seq
            if not distinct:
                continue
            matched = [t for t in distinct if t in sentence_set]
            if len(matched) == len(distinct):
                candidates.append((1.0, len(distinct), p))
                continue
            run = self._longest_run(distinct, sentence_seq)
            if len(run) >= 2 and len(run) / len(distinct) >= 0.5:
                owners = 0
                for o in products:
                    oseq = name_seqs[id(o)]
                    if any(oseq[i:i + len(run)] == run for i in range(len(oseq) - len(run) + 1)):
                        owners += 1
                if owners == 1:
                    candidates.append((len(run) / len(distinct), len(distinct), p))
        candidates.sort(key=lambda x: (-x[0], -x[1]))

        chosen: List[Product] = []
        covered: set = set()
        for _, _, p in candidates:
            brand_tokens = {normalize_token(t) for t in tokenize(p.brand)}
            toks = set(name_seqs[id(p)]) - brand_tokens
            if toks and toks <= covered:   # already inside a longer, more specific match
                continue
            chosen.append(p)
            covered |= toks
            if len(chosen) >= max_results:
                break
        return chosen
