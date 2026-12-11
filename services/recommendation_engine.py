"""Smart recommendations.

OOP concepts shown here
-----------------------
* Abstraction   : ScoringStrategy is an abstract base class (cannot be used directly).
* Inheritance   : FeatureStrategy, BrandStrategy, BudgetStrategy, ValueStrategy extend it.
* Polymorphism  : the engine calls .score() on every strategy without caring which one it is.
Adding a new rule later only needs a new subclass - the engine does not change.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from database.db_manager import ProductDatabase
from models.product import Product
from utils.helpers import format_price, product_search_text, requirement_groups


@dataclass
class UserPreferences:
    budget_min: Optional[float] = None
    budget_max: Optional[float] = None
    category: Optional[str] = None
    brands: List[str] = field(default_factory=list)
    requirements: str = ""            # free text, e.g. "gaming with good battery"
    must_have_features: List[str] = field(default_factory=list)


@dataclass
class Recommendation:
    product: Product
    score: float
    reasons: List[str]

    @property
    def explanation(self) -> str:
        return " ".join(self.reasons)


class ScoringStrategy(ABC):
    """One rule that rates a product from 0.0 (bad) to 1.0 (great)."""

    weight: float = 1.0

    @abstractmethod
    def applies(self, prefs: UserPreferences) -> bool:
        """Should this rule be used for the given preferences?"""

    @abstractmethod
    def score(self, product: Product, prefs: UserPreferences, currency: str) -> Tuple[float, Optional[str]]:
        """Return (score between 0 and 1, human readable reason or None)."""


class FeatureStrategy(ScoringStrategy):
    weight = 0.45

    @staticmethod
    def _groups(prefs: UserPreferences):
        text = f"{prefs.requirements} {' '.join(prefs.must_have_features)}"
        return requirement_groups(text)

    def applies(self, prefs: UserPreferences) -> bool:
        return bool(self._groups(prefs))

    def score(self, product, prefs, currency):
        groups = self._groups(prefs)
        text = product_search_text(product)
        matched = [label for label, terms in groups if any(t in text for t in terms)]
        missed = [label for label, _ in groups if label not in matched]
        value = len(matched) / len(groups)
        if matched and missed:
            reason = f"Matches {len(matched)} of {len(groups)} needs ({', '.join(matched)}); not clearly listed: {', '.join(missed)}."
        elif matched:
            reason = f"Matches all your needs: {', '.join(matched)}."
        else:
            reason = f"No clear match for: {', '.join(missed)}."
        return value, reason


class BrandStrategy(ScoringStrategy):
    weight = 0.2

    def applies(self, prefs):
        return bool(prefs.brands)

    def score(self, product, prefs, currency):
        wanted = {b.lower() for b in prefs.brands}
        if product.brand.lower() in wanted:
            return 1.0, f"It is from your preferred brand ({product.brand})."
        return 0.0, None


class BudgetStrategy(ScoringStrategy):
    """Inside the budget, products that use more of it tend to be more capable."""
    weight = 0.2

    def applies(self, prefs):
        return prefs.budget_max is not None

    def score(self, product, prefs, currency):
        budget = prefs.budget_max
        if product.price > budget:
            return 0.0, None
        used = product.price / budget if budget else 0
        value = 0.5 + 0.5 * used
        return value, (f"Priced at {format_price(product.price, currency)}, within your budget of "
                       f"{format_price(budget, currency)}.")


class ValueStrategy(ScoringStrategy):
    """General quality signals: longer warranty and more listed features."""
    weight = 0.15

    def applies(self, prefs):
        return True

    def score(self, product, prefs, currency):
        warranty = min(product.warranty_months / 36, 1.0)
        features = min(len(product.features) / 4, 1.0)
        value = 0.5 * warranty + 0.5 * features
        bits = []
        if product.warranty_months >= 24:
            bits.append(f"a long warranty ({product.warranty_text})")
        if len(product.features) >= 4:
            bits.append(f"{len(product.features)} listed features")
        reason = f"Extra value: {' and '.join(bits)}." if bits else None
        return value, reason


class RecommendationEngine:
    def __init__(self, database: ProductDatabase, currency: str = "₹",
                 strategies: Optional[List[ScoringStrategy]] = None):
        self._db = database
        self._currency = currency
        self._strategies = strategies or [FeatureStrategy(), BrandStrategy(), BudgetStrategy(), ValueStrategy()]

    def _candidates(self, prefs: UserPreferences) -> List[Product]:
        return self._db.search_products(category=prefs.category, min_price=prefs.budget_min,
                                        max_price=prefs.budget_max)

    def recommend(self, prefs: UserPreferences, top_n: int = 5) -> List[Recommendation]:
        candidates = self._candidates(prefs)
        if not candidates:
            return []
        active = [s for s in self._strategies if s.applies(prefs)]
        total_weight = sum(s.weight for s in active) or 1.0

        results: List[Recommendation] = []
        for product in candidates:
            total, reasons = 0.0, []
            for strategy in active:
                value, reason = strategy.score(product, prefs, self._currency)
                total += value * strategy.weight / total_weight
                if reason:
                    reasons.append(reason)
            results.append(Recommendation(product, round(total, 4), reasons))

        # a product that satisfies none of the stated needs is not a recommendation
        if any(isinstance(s, FeatureStrategy) for s in active):
            feature_scores = {id(r.product): self._feature_value(r.product, prefs) for r in results}
            if any(v > 0 for v in feature_scores.values()):
                results = [r for r in results if feature_scores[id(r.product)] > 0]

        results.sort(key=lambda r: (-r.score, r.product.price))
        return results[:top_n]

    def _feature_value(self, product: Product, prefs: UserPreferences) -> float:
        for s in self._strategies:
            if isinstance(s, FeatureStrategy) and s.applies(prefs):
                return s.score(product, prefs, self._currency)[0]
        return 1.0

    def no_result_message(self, prefs: UserPreferences) -> str:
        parts = []
        if prefs.category:
            parts.append(f"category '{prefs.category}'")
        if prefs.budget_max is not None:
            parts.append(f"a budget up to {format_price(prefs.budget_max, self._currency)}")
        if prefs.budget_min is not None:
            parts.append(f"a minimum of {format_price(prefs.budget_min, self._currency)}")
        where = " with " + " and ".join(parts) if parts else ""
        return (f"No products in the catalogue{where} were found. "
                "Try increasing the budget or choosing a different category.")
