"""SQLite storage for products and conversation history.

OOP concepts shown here
-----------------------
* Encapsulation : the sqlite connection is private to the class; the rest of
                  the app only calls add/update/delete/get/search methods.
* Abstraction   : callers never write SQL.

All SQL uses "?" placeholders (parameterised queries) to prevent SQL injection.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, List, Optional

import pandas as pd

from models.product import Product
from utils.helpers import parse_semicolon_list


class ProductDatabase:
    def __init__(self, db_path: str | Path):
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        # For in-memory DBs we must keep ONE connection alive, otherwise data vanishes.
        self._shared_conn: Optional[sqlite3.Connection] = None
        if self._db_path == ":memory:":
            self._shared_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._shared_conn.row_factory = sqlite3.Row
        self._create_tables()

    # ---- connection handling ----------------------------------------------
    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self._shared_conn is not None:
            conn = self._shared_conn
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            return
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _create_tables(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS products (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    product_id TEXT UNIQUE,
                    name TEXT NOT NULL,
                    brand TEXT,
                    category TEXT,
                    price REAL NOT NULL CHECK (price >= 0),
                    specifications TEXT,
                    features TEXT,
                    warranty_months INTEGER DEFAULT 12,
                    description TEXT,
                    data_source TEXT
                )"""
            )
            conn.execute(
                """CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )"""
            )

    # ---- Create ------------------------------------------------------------
    def add_product(self, product: Product) -> int:
        if not product.product_id:
            product.product_id = self._next_product_id(product.category)
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO products
                   (product_id, name, brand, category, price, specifications,
                    features, warranty_months, description, data_source)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                self._values(product),
            )
            product.db_id = cur.lastrowid
            return cur.lastrowid

    def _values(self, p: Product) -> tuple:
        d = p.to_dict()
        return (d["product_id"], d["name"], d["brand"], d["category"], d["price"],
                d["specifications"], d["features"], d["warranty_months"],
                d["description"], d["data_source"])

    def _next_product_id(self, category: str) -> str:
        prefix = (category[:2] or "PR").upper()
        with self._connect() as conn:
            n = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
            candidate = f"{prefix}{n + 1:03d}"
            while conn.execute("SELECT 1 FROM products WHERE product_id=?", (candidate,)).fetchone():
                n += 1
                candidate = f"{prefix}{n + 1:03d}"
        return candidate

    # ---- Read --------------------------------------------------------------
    def get_all_products(self) -> List[Product]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM products ORDER BY id").fetchall()
        return [Product.from_dict(dict(r)) for r in rows]

    def get_product_by_id(self, db_id: int) -> Optional[Product]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM products WHERE id=?", (db_id,)).fetchone()
        return Product.from_dict(dict(row)) if row else None

    def get_product_by_name(self, name: str) -> Optional[Product]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM products WHERE LOWER(name)=LOWER(?)", (name.strip(),)
            ).fetchone()
        return Product.from_dict(dict(row)) if row else None

    def count(self) -> int:
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]

    def get_categories(self) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT category FROM products WHERE category<>'' ORDER BY category"
            ).fetchall()
        return [r[0] for r in rows]

    def get_brands(self) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT brand FROM products WHERE brand<>'' ORDER BY brand"
            ).fetchall()
        return [r[0] for r in rows]

    def search_products(self, keyword: str = "", category: Optional[str] = None,
                        brand: Optional[str] = None, min_price: Optional[float] = None,
                        max_price: Optional[float] = None) -> List[Product]:
        """SQL-level search. Keyword matches name, brand, category, specs, features, description."""
        sql, params = "SELECT * FROM products WHERE 1=1", []
        if keyword and keyword.strip():
            for token in keyword.lower().split():
                like = f"%{token}%"
                sql += (" AND (LOWER(name) LIKE ? OR LOWER(brand) LIKE ? OR LOWER(category) LIKE ?"
                        " OR LOWER(specifications) LIKE ? OR LOWER(features) LIKE ?"
                        " OR LOWER(description) LIKE ?)")
                params += [like] * 6
        if category:
            sql += " AND LOWER(category)=LOWER(?)"
            params.append(category)
        if brand:
            sql += " AND LOWER(brand)=LOWER(?)"
            params.append(brand)
        if min_price is not None:
            sql += " AND price>=?"
            params.append(min_price)
        if max_price is not None:
            sql += " AND price<=?"
            params.append(max_price)
        sql += " ORDER BY price"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [Product.from_dict(dict(r)) for r in rows]

    # ---- Update / Delete ---------------------------------------------------
    def update_product(self, db_id: int, product: Product) -> bool:
        d = product.to_dict()
        with self._connect() as conn:
            cur = conn.execute(
                """UPDATE products SET name=?, brand=?, category=?, price=?, specifications=?,
                   features=?, warranty_months=?, description=?, data_source=? WHERE id=?""",
                (d["name"], d["brand"], d["category"], d["price"], d["specifications"],
                 d["features"], d["warranty_months"], d["description"], d["data_source"], db_id),
            )
            return cur.rowcount > 0

    def delete_product(self, db_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM products WHERE id=?", (db_id,))
            return cur.rowcount > 0

    # ---- CSV import --------------------------------------------------------
    def import_csv(self, csv_path: str | Path, skip_existing: bool = True) -> int:
        """Load products from a CSV file. Returns how many rows were added."""
        df = pd.read_csv(csv_path).fillna("")
        added = 0
        for row in df.to_dict(orient="records"):
            row.pop("id", None)
            try:
                product = Product.from_dict(row)
            except ValueError:
                continue  # skip invalid rows instead of crashing
            if skip_existing and self.get_product_by_name(product.name):
                continue
            try:
                self.add_product(product)
                added += 1
            except sqlite3.IntegrityError:
                continue  # duplicate product_id
        return added

    def seed_if_empty(self, csv_path: str | Path) -> int:
        if self.count() == 0 and Path(csv_path).exists():
            return self.import_csv(csv_path)
        return 0

    def export_csv(self, csv_path: str | Path) -> None:
        pd.DataFrame([p.to_dict() for p in self.get_all_products()]).drop(
            columns=["id"], errors="ignore").to_csv(csv_path, index=False)

    # ---- Conversation history ---------------------------------------------
    def save_message(self, session_id: str, role: str, content: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO conversations (session_id, role, content) VALUES (?,?,?)",
                (session_id, role, content),
            )

    def load_conversation(self, session_id: str) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT role, content FROM conversations WHERE session_id=? ORDER BY id",
                (session_id,),
            ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in rows]

    def clear_conversation(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM conversations WHERE session_id=?", (session_id,))
