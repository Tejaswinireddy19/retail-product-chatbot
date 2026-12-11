"""Side-by-side product comparison.

Builds a table (pandas DataFrame) of price, brand, warranty, every specification
and the feature list, highlights which rows differ, and can explain which product
best matches a stated requirement.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from models.product import Product
from utils.helpers import format_price, product_search_text, requirement_groups


@dataclass
class ComparisonResult:
    table: pd.DataFrame
    differing_rows: List[str]
    summary: List[str] = field(default_factory=list)
    winner: Optional[Product] = None
    explanation: str = ""


class ProductComparator:
    MIN_PRODUCTS = 2

    def __init__(self, currency: str = "₹"):
        self._currency = currency

    # ------------------------------------------------------------------ table
    def build_table(self, products: List[Product]) -> pd.DataFrame:
        """Rows = attributes, columns = product names."""
        self._validate(products)
        names = self._unique_names(products)
        rows: Dict[str, List[str]] = {
            "Brand": [p.brand for p in products],
            "Category": [p.category for p in products],
            "Price": [format_price(p.price, self._currency) for p in products],
            "Warranty": [p.warranty_text for p in products],
        }
        spec_keys: List[str] = []
        for p in products:
            for k in p.specifications:
                if k not in spec_keys:
                    spec_keys.append(k)
        for key in spec_keys:
            rows[key] = [p.specifications.get(key, "Not listed") for p in products]
        rows["Features"] = [", ".join(p.features) or "Not listed" for p in products]
        return pd.DataFrame(rows, index=names).T

    @staticmethod
    def _unique_names(products: List[Product]) -> List[str]:
        names, seen = [], {}
        for p in products:
            seen[p.name] = seen.get(p.name, 0) + 1
            names.append(p.name if seen[p.name] == 1 else f"{p.name} ({seen[p.name]})")
        return names

    def _validate(self, products: List[Product]) -> None:
        if not products or len(products) < self.MIN_PRODUCTS:
            raise ValueError("Please select at least two products to compare.")

    # ------------------------------------------------------------ differences
    @staticmethod
    def differing_rows(table: pd.DataFrame) -> List[str]:
        return [row for row in table.index if table.loc[row].nunique() > 1]

    # --------------------------------------------------------------- summary
    def summarize(self, products: List[Product]) -> List[str]:
        """Plain-language facts that follow directly from the data (no guessing)."""
        self._validate(products)
        lines = []
        cheapest = min(products, key=lambda p: p.price)
        priciest = max(products, key=lambda p: p.price)
        if cheapest.price == priciest.price:
            lines.append(f"All selected products cost the same ({format_price(cheapest.price, self._currency)}).")
        else:
            diff = priciest.price - cheapest.price
            lines.append(
                f"{cheapest.name} is the cheapest at {format_price(cheapest.price, self._currency)}; "
                f"{priciest.name} costs {format_price(diff, self._currency)} more."
            )
        best_warranty = max(products, key=lambda p: p.warranty_months)
        if len({p.warranty_months for p in products}) > 1:
            lines.append(f"{best_warranty.name} has the longest warranty ({best_warranty.warranty_text}).")
        else:
            lines.append(f"All products have the same warranty ({best_warranty.warranty_text}).")
        most_features = max(products, key=lambda p: len(p.features))
        if len({len(p.features) for p in products}) > 1:
            lines.append(f"{most_features.name} lists the most features ({len(most_features.features)}).")
        return lines

    # ---------------------------------------------------- requirement matching
    def best_match(self, products: List[Product], requirements: str) -> tuple[Optional[Product], str]:
        """Pick the product that satisfies most of the user's stated needs."""
        self._validate(products)
        groups = requirement_groups(requirements or "")
        if not groups:
            cheapest = min(products, key=lambda p: p.price)
            return None, ("No specific requirements were given, so there is no single 'best' product. "
                          f"If price is your priority, {cheapest.name} is the lowest priced.")

        results = []
        for p in products:
            text = product_search_text(p)
            matched = [label for label, terms in groups if any(t in text for t in terms)]
            missed = [label for label, _ in groups if label not in matched]
            results.append((len(matched), -p.price, p, matched, missed))
        results.sort(key=lambda r: (r[0], r[1]), reverse=True)
        top = results[0]
        if top[0] == 0:
            return None, ("None of the selected products clearly match your requirements "
                          f"({', '.join(label for label, _ in groups)}) in the catalogue data.")
        tied = [r for r in results if r[0] == top[0]]
        winner = top[2]
        parts = [f"{winner.name} matches {top[0]} of {len(groups)} requirement(s): {', '.join(top[3])}."]
        if top[4]:
            parts.append(f"It does not clearly mention: {', '.join(top[4])}.")
        if len(tied) > 1:
            parts.append(f"{len(tied)} products matched equally, so the lower price ({format_price(winner.price, self._currency)}) was used as the tie-breaker.")
        for r in results[1:]:
            parts.append(f"{r[2].name} matches {r[0]} of {len(groups)}.")
        return winner, " ".join(parts)

    # ------------------------------------------------------------- one-call API
    def compare(self, products: List[Product], requirements: str = "") -> ComparisonResult:
        table = self.build_table(products)
        winner, explanation = self.best_match(products, requirements) if requirements.strip() else (None, "")
        return ComparisonResult(
            table=table,
            differing_rows=self.differing_rows(table),
            summary=self.summarize(products),
            winner=winner,
            explanation=explanation,
        )
