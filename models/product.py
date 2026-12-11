"""Product model.

OOP concepts shown here
-----------------------
* Class / object  : Product represents one item in the catalogue.
* Encapsulation   : data is kept in "private" attributes (_price) and exposed
                    through properties that validate input.
* Abstraction     : callers use to_document() / to_dict() without knowing how
                    the text is built.
* Inheritance     : ExternalProduct extends Product for web results so the
                    rest of the code can treat both the same way (polymorphism).
"""
from __future__ import annotations

from typing import Dict, List, Optional

from utils.helpers import format_price, parse_semicolon_list, parse_specs, specs_to_text


class Product:
    SOURCE_LOCAL = "local"

    def __init__(
        self,
        name: str,
        brand: str,
        category: str,
        price: float,
        specifications: Optional[Dict[str, str]] = None,
        features: Optional[List[str]] = None,
        warranty_months: int = 12,
        description: str = "",
        product_id: Optional[str] = None,
        data_source: str = "SAMPLE (demonstration data, not a verified market price)",
        db_id: Optional[int] = None,
    ):
        if not name or not str(name).strip():
            raise ValueError("Product name cannot be empty")
        self.db_id = db_id
        self.product_id = product_id
        self.name = str(name).strip()
        self.brand = str(brand).strip()
        self.category = str(category).strip()
        self._price = 0.0
        self.price = price  # goes through the validating setter
        self.specifications = specifications or {}
        self.features = features or []
        self.warranty_months = int(warranty_months or 0)
        self.description = description or ""
        self.data_source = data_source

    # ---- encapsulated price ------------------------------------------------
    @property
    def price(self) -> float:
        return self._price

    @price.setter
    def price(self, value) -> None:
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError("Price must be a number")
        if value < 0:
            raise ValueError("Price cannot be negative")
        self._price = value

    # ---- helpers -----------------------------------------------------------
    @property
    def source_type(self) -> str:
        return self.SOURCE_LOCAL

    @property
    def warranty_text(self) -> str:
        if self.warranty_months <= 0:
            return "Not specified"
        if self.warranty_months % 12 == 0:
            years = self.warranty_months // 12
            return f"{years} year{'s' if years > 1 else ''}"
        return f"{self.warranty_months} months"

    def to_document(self) -> str:
        """Plain-text form used for embeddings (RAG) and LLM context."""
        specs = specs_to_text(self.specifications)
        feats = "; ".join(self.features)
        return (
            f"Product: {self.name}. Brand: {self.brand}. Category: {self.category}. "
            f"Price: {format_price(self.price)} (sample catalogue price). "
            f"Specifications: {specs}. Features: {feats}. "
            f"Warranty: {self.warranty_text}. Description: {self.description}"
        )

    def to_dict(self) -> dict:
        return {
            "id": self.db_id,
            "product_id": self.product_id,
            "name": self.name,
            "brand": self.brand,
            "category": self.category,
            "price": self.price,
            "specifications": specs_to_text(self.specifications),
            "features": "; ".join(self.features),
            "warranty_months": self.warranty_months,
            "description": self.description,
            "data_source": self.data_source,
        }

    @classmethod
    def from_dict(cls, row: dict) -> "Product":
        return cls(
            name=row["name"],
            brand=row.get("brand", ""),
            category=row.get("category", ""),
            price=row.get("price", 0),
            specifications=parse_specs(row.get("specifications")),
            features=parse_semicolon_list(row.get("features")),
            warranty_months=int(row.get("warranty_months") or 0),
            description=str(row.get("description") or ""),
            product_id=row.get("product_id"),
            data_source=str(row.get("data_source") or "SAMPLE"),
            db_id=row.get("id"),
        )

    def __repr__(self) -> str:
        return f"Product({self.name!r}, {self.brand!r}, {self.category!r}, {self.price:.0f})"

    def __eq__(self, other) -> bool:
        return isinstance(other, Product) and (self.name, self.brand) == (other.name, other.brand)

    def __hash__(self) -> int:
        return hash((self.name, self.brand))


class ExternalProduct(Product):
    """A product found on the web (NOT in the local catalogue).

    Price is optional because we only show a price when a source states one.
    """

    def __init__(self, name: str, source_url: str, snippet: str = "",
                 price_text: Optional[str] = None, source_title: str = ""):
        super().__init__(name=name, brand="", category="External", price=0,
                         description=snippet, data_source="EXTERNAL WEB SEARCH")
        self.source_url = source_url
        self.source_title = source_title
        self.price_text = price_text

    @property
    def source_type(self) -> str:  # polymorphism: overrides parent behaviour
        return "external"

    def to_document(self) -> str:
        price = self.price_text or "Price not verified"
        return f"External result: {self.name}. {self.description} Price info: {price}. Source: {self.source_url}"
