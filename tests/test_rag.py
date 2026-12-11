from services.embedding_service import EmbeddingService, HashingEmbedder
from services.rag_pipeline import RAGPipeline
from utils.helpers import chunk_text


def test_index_contains_products_and_documents(db, rag):
    assert rag.size > db.count()  # products + document chunks


def test_retrieves_relevant_product(rag):
    chunks = rag.retrieve("gaming laptop with RTX graphics", top_k=5)
    assert chunks
    assert any("Gaming" in c.source or "Legion" in c.source or "Victus" in c.source or "Nitro" in c.source for c in chunks)


def test_retrieves_document_knowledge(rag):
    chunks = rag.retrieve("how much RAM do I need for programming", top_k=3)
    assert chunks[0].kind == "document" and "laptops" in chunks[0].source


def test_kind_filter(rag):
    assert all(c.kind == "document" for c in rag.retrieve("warranty", top_k=5, kind="document"))
    assert all(c.kind == "product" for c in rag.retrieve("warranty", top_k=5, kind="product"))


def test_irrelevant_query_returns_nothing(rag):
    assert rag.retrieve("xyzzy plugh frobnicate", top_k=5) == []


def test_empty_query_returns_nothing(rag):
    assert rag.retrieve("   ") == []


def test_unbuilt_index_returns_nothing():
    assert RAGPipeline(EmbeddingService(backend="hashing")).retrieve("phone") == []


def test_rebuild_skipped_when_unchanged_and_refreshed_when_changed(db):
    pipe = RAGPipeline(EmbeddingService(backend="hashing"))
    n1 = pipe.build_index(db.get_all_products())
    assert pipe.build_index(db.get_all_products()) == n1
    from models.product import Product
    db.add_product(Product("Zephyr Quantum X1", "Zephyr", "Smartphones", 9999, description="unique zephyr phone"))
    assert pipe.build_index(db.get_all_products()) == n1 + 1
    assert pipe.retrieve("zephyr quantum", 1)[0].source == "Zephyr Quantum X1"


def test_chunking_overlaps_and_covers_text():
    text = " ".join(f"Sentence number {i} is here." for i in range(80))
    chunks = chunk_text(text, chunk_size=200, overlap=30)
    assert len(chunks) > 5 and all(len(c) <= 230 for c in chunks)
    assert chunks[0].startswith("Sentence number 0") and "79" in chunks[-1]


def test_short_text_single_chunk():
    assert chunk_text("short", 200, 20) == ["short"]


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder()
    a, b = e.embed(["gaming laptop"]), e.embed(["gaming laptop"])
    assert a == b and abs(sum(x * x for x in a[0]) - 1) < 1e-6


def test_embedding_service_falls_back_when_model_unavailable(monkeypatch):
    import services.embedding_service as es

    class Boom:
        def __init__(self, *a, **k): raise OSError("no internet")

    monkeypatch.setattr(es, "SentenceTransformerEmbedder", Boom)
    svc = es.EmbeddingService(backend="auto")
    assert "fallback" in svc.backend_name and svc.warning
    assert len(svc.embed_query("hello")) == 384
