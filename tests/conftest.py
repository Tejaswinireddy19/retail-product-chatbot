"""Shared fixtures. Tests use an in-memory database, the offline hashing embedder and
fake LLM / web-search clients, so they run fast and never need internet or API keys."""
import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from database.db_manager import ProductDatabase
from services.ai_chatbot import AIChatbot
from services.embedding_service import EmbeddingService
from services.external_search import ExternalProductSearch
from services.product_comparator import ProductComparator
from services.product_search import ProductSearch
from services.rag_pipeline import RAGPipeline
from services.recommendation_engine import RecommendationEngine
from tests.fakes import FakeTavily

CSV = ROOT / "data" / "retail_products.csv"
DOCS = ROOT / "data" / "docs"


@pytest.fixture()
def db():
    database = ProductDatabase(":memory:")
    database.import_csv(CSV)
    return database


@pytest.fixture()
def search(db):
    return ProductSearch(db)


@pytest.fixture()
def comparator():
    return ProductComparator()


@pytest.fixture()
def recommender(db):
    return RecommendationEngine(db)


@pytest.fixture()
def rag(db):
    pipeline = RAGPipeline(EmbeddingService(backend="hashing"))
    pipeline.build_index(db.get_all_products(), DOCS)
    return pipeline


@pytest.fixture()
def fake_web():
    return ExternalProductSearch(client=FakeTavily())


@pytest.fixture()
def make_bot(db, search, comparator, recommender, rag):
    def _make(llm=None, external=None):
        return AIChatbot(search, comparator, recommender, rag, external, llm)
    return _make
