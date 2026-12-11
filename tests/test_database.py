import sqlite3

import pytest

from database.db_manager import ProductDatabase
from models.product import Product


def make(name="Test Phone"):
    return Product(name, "Acme", "Smartphones", 12345, {"RAM": "8GB"}, ["5G"], 12, "A phone")


def test_csv_import_loads_at_least_100_products(db):
    assert db.count() >= 100
    assert set(db.get_categories()) >= {"Smartphones", "Laptops", "Headphones", "Smartwatches", "Tablets", "Accessories"}


def test_import_is_idempotent(db):
    before = db.count()
    assert db.import_csv("data/retail_products.csv") == 0
    assert db.count() == before


def test_add_and_get(db):
    new_id = db.add_product(make())
    got = db.get_product_by_id(new_id)
    assert got.name == "Test Phone" and got.price == 12345 and got.specifications == {"RAM": "8GB"}
    assert got.product_id  # auto-generated


def test_get_by_name_case_insensitive(db):
    db.add_product(make())
    assert db.get_product_by_name("test PHONE").brand == "Acme"


def test_update(db):
    new_id = db.add_product(make())
    p = db.get_product_by_id(new_id)
    p.price = 9999
    assert db.update_product(new_id, p) is True
    assert db.get_product_by_id(new_id).price == 9999


def test_update_missing_returns_false(db):
    assert db.update_product(999999, make()) is False


def test_delete(db):
    new_id = db.add_product(make())
    assert db.delete_product(new_id) is True
    assert db.get_product_by_id(new_id) is None
    assert db.delete_product(new_id) is False


def test_search_filters(db):
    assert all(p.brand == "Apple" for p in db.search_products(brand="apple"))
    assert all(p.price <= 2000 for p in db.search_products(max_price=2000))


def test_sql_injection_is_harmless(db):
    before = db.count()
    assert db.search_products("'; DROP TABLE products; --") == []
    assert db.count() == before


def test_negative_price_rejected():
    with pytest.raises(ValueError):
        Product("Bad", "X", "Y", -5)


def test_empty_name_rejected():
    with pytest.raises(ValueError):
        Product("   ", "X", "Y", 5)


def test_duplicate_product_id_rejected(db):
    p = make("One"); p.product_id = "DUP001"; db.add_product(p)
    q = make("Two"); q.product_id = "DUP001"
    with pytest.raises(sqlite3.IntegrityError):
        db.add_product(q)


def test_conversation_history(db):
    db.save_message("s1", "user", "hello")
    db.save_message("s1", "assistant", "hi")
    db.save_message("s2", "user", "other")
    assert db.load_conversation("s1") == [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    db.clear_conversation("s1")
    assert db.load_conversation("s1") == [] and len(db.load_conversation("s2")) == 1


def test_file_database_persists(tmp_path):
    path = tmp_path / "x.db"
    ProductDatabase(path).add_product(make())
    assert ProductDatabase(path).count() == 1


def test_export_csv_roundtrip(db, tmp_path):
    out = tmp_path / "out.csv"
    db.export_csv(out)
    fresh = ProductDatabase(":memory:")
    assert fresh.import_csv(out) == db.count()
