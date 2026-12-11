"""Central configuration.

All settings are read from environment variables (loaded from a local .env file).
API keys are NEVER hard-coded and never sent to the browser.
"""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Immutable settings object (frozen = cannot be changed after creation)."""

    base_dir: Path = BASE_DIR
    csv_path: Path = BASE_DIR / "data" / "retail_products.csv"
    docs_dir: Path = BASE_DIR / "data" / "docs"
    db_path: Path = BASE_DIR / "database" / "retail.db"
    chroma_dir: Path = BASE_DIR / "chroma_store"

    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    tavily_api_key: str = os.getenv("TAVILY_API_KEY", "")

    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    currency: str = os.getenv("CURRENCY_SYMBOL", "₹")

    rag_top_k: int = 5
    max_history_turns: int = 6
    chunk_size: int = 600
    chunk_overlap: int = 80

    @property
    def has_llm_key(self) -> bool:
        return bool(self.gemini_api_key) and "your_" not in self.gemini_api_key

    @property
    def has_search_key(self) -> bool:
        return bool(self.tavily_api_key) and "your_" not in self.tavily_api_key


def get_settings() -> Settings:
    return Settings()
