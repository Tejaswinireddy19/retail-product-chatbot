# 🛍️ AI-Powered Smart Retail Product Assistant

A retail chatbot that searches, compares and recommends electronics, answers questions with
**RAG (Retrieval-Augmented Generation)**, and looks up products outside the local catalogue through a web-search API.

Built with Python, Streamlit, SQLite, Pandas, Sentence Transformers, ChromaDB, Google Gemini and Tavily.

> **Data notice:** the 112 products in `data/retail_products.csv` are **sample demonstration data**.
> Names are fictional or generic and prices are **not verified market prices**.

---

## 1. Project introduction
Shoppers ask questions such as *"Which phone under ₹20,000 has the best battery?"* or *"Compare these two laptops"*.
This project answers them in natural language, using facts from a product database instead of letting a language
model guess.

## 2. Problem statement
- Product information is scattered, and filtering by hand is slow.
- Plain chatbots built on language models can **hallucinate** specifications and prices.
- Fixed keyword search cannot understand different ways of asking the same question.

## 3. Existing system
Keyword search boxes and filter menus on shopping sites; rule-based chatbots with hard-coded `if/else` answers;
general chatbots with no access to the store's own data.

## 4. Proposed system
A hybrid assistant:
1. **Structured search** in SQLite for names, brands, categories, specs and price filters.
2. **RAG** (ChromaDB + embeddings) for meaning-based retrieval from products and buying-guide documents.
3. **External search** (Tavily) for products not in the catalogue, with source links and trust rules for prices.
4. **LLM** (Gemini) that writes the answer using *only* the retrieved facts.
5. **Safe fallback:** if the LLM or web search is unavailable, the app still answers from database facts.

## 5. Objectives
- Natural-language Q&A with follow-up support and conversation history.
- Dynamic search and price filtering (no hard-coded product names).
- Side-by-side comparison with a differences table and requirement matching.
- Explainable recommendations.
- A proper RAG pipeline and honest external search.
- Clean OOP design, tests and secure key handling.

## 6. Technologies used
| Technology | Purpose | Cost |
|---|---|---|
| Python 3.10–3.12 | Language | Free |
| Streamlit | Web UI | Free, open source |
| SQLite | Product and chat storage | Free (built into Python) |
| Pandas | Tables, CSV | Free |
| Sentence Transformers (`all-MiniLM-L6-v2`) | Embeddings, runs on your CPU | Free, ~90 MB download |
| ChromaDB | Vector database (saved on disk) | Free |
| **Google Gemini API** | LLM answers | **Free tier with rate limits**, paid beyond it |
| **Tavily API** | Web search | **Free tier with a monthly quota** (about 1,000 searches; check their site), paid beyond it |
| Pytest | Testing | Free |

Only Gemini and Tavily need API keys. Everything else is free and runs locally.
**Without any keys the app still works**: search, compare, recommend and rule-based chat all run.

## 7. System architecture
```
┌──────────────────────────── Streamlit UI (app.py) ────────────────────────────┐
│ Chatbot │ Search │ Compare │ Recommend │ Details │ Web Search │ Manage │ About │
└───────────────┬───────────────────────────────────────────────────────────────┘
                │
        ┌───────▼────────┐        ┌────────────────────┐
        │   AIChatbot    │───────▶│ LLMClient (Gemini) │
        └─┬────┬────┬────┘        └────────────────────┘
          │    │    │
 ┌────────▼┐ ┌─▼──────────┐ ┌────▼───────────┐ ┌──────────────────┐
 │Product  │ │RAGPipeline │ │Recommendation  │ │ExternalProduct   │
 │Search   │ │(ChromaDB + │ │Engine +        │ │Search (Tavily)   │
 │         │ │Embeddings) │ │ProductComparator│ │                  │
 └────┬────┘ └─────┬──────┘ └────────┬───────┘ └──────────────────┘
      └────────────┴─────────────────┘
              ┌────▼─────────┐
              │ProductDatabase│ SQLite: products, conversations
              └──────────────┘
```

## 8. Data flow diagram
```
User question
   │
   ▼
Intent detection ──► compare │ recommend │ search │ product info │ web │ knowledge │ follow-up │ general
   │
   ▼
Gather facts ──► SQLite search / RAG retrieval / (optional) Tavily web search
   │
   ▼
Build prompt = strict rules + ONLY the gathered facts + recent chat history
   │
   ├──► Gemini writes answer ──► shown to user (with tables / sources)
   └──► (if no LLM or error) rule-based answer from the same facts
   │
   ▼
Save message to history (SQLite) and remember last products for follow-ups
```

## 9. RAG workflow
1. **Read:** products from SQLite (loaded from the CSV) and `data/docs/*.md` (buying guides, store policies).
2. **Convert:** each product becomes one text document (`Product.to_document()`).
3. **Chunk:** long documents are split into ~600-character overlapping chunks.
4. **Embed:** `EmbeddingService` turns text into vectors.
5. **Store:** vectors go into ChromaDB (`chroma_store/`, cosine distance). The index is only rebuilt when the data changes.
6. **Retrieve:** the question is embedded; the top matches are re-ranked with a blend of **70% semantic similarity + 30% keyword overlap**.
7. **Augment:** retrieved text is placed into the LLM prompt as the only allowed context.
8. **Generate:** Gemini answers from that context.
9. **Missing information:** results below a relevance threshold are dropped. If nothing is left, the bot says it does not know and **does not call the LLM**, so nothing can be invented.

## 10. Database explanation
SQLite file: `database/retail.db` (created on first run and seeded from the CSV).

`products`: `id, product_id (unique), name, brand, category, price (>= 0), specifications, features, warranty_months, description, data_source`

`conversations`: `id, session_id, role, content, created_at`

All SQL uses `?` placeholders, so SQL injection is not possible (there is a test for it).
Operations: add, update, delete, get by id/name, search with filters, import/export CSV, save/load/clear chat.

## 11. OOP concepts
| Class | File | Role | OOP idea |
|---|---|---|---|
| `Product` | `models/product.py` | One catalogue item | **Encapsulation:** `price` is validated by a property |
| `ExternalProduct(Product)` | `models/product.py` | Web result | **Inheritance + polymorphism** (overrides `source_type`, `to_document`) |
| `ProductDatabase` | `database/db_manager.py` | All SQLite access | **Encapsulation/abstraction:** no SQL outside this class |
| `ProductSearch` | `services/product_search.py` | Dynamic search, price filters, sentence parsing | Reads categories/brands from the DB |
| `BaseEmbedder` → `SentenceTransformerEmbedder`, `HashingEmbedder` | `services/embedding_service.py` | Embedding backends | **Abstraction + polymorphism** |
| `EmbeddingService` | same | Facade with automatic fallback | Facade pattern |
| `RAGPipeline` | `services/rag_pipeline.py` | Index and retrieve | Composition (uses EmbeddingService + ChromaDB) |
| `ProductComparator` | `services/product_comparator.py` | Comparison tables and best match | Single responsibility |
| `ScoringStrategy` (abstract) → `FeatureStrategy`, `BrandStrategy`, `BudgetStrategy`, `ValueStrategy` | `services/recommendation_engine.py` | Scoring rules | **Strategy pattern:** add a rule by adding a subclass |
| `RecommendationEngine` | same | Ranks products | Polymorphic calls to strategies |
| `ExternalProductSearch` | `services/external_search.py` | Tavily search, retries, error handling | Dependency injection (fake client in tests) |
| `LLMClient` → `GeminiClient` | `services/ai_chatbot.py` | LLM interface | Swap providers without touching the chatbot |
| `AIChatbot` | same | Orchestrates everything | Composition |

## 12. Features
- 💬 Chatbot with follow-ups, history, **Clear chat** and **New conversation**
- 🔎 Search by name, brand, category, specification; price range slider; sorting; CSV download
- 💰 Below / above / between prices, cheapest product, sort by price
- ⚖️ Compare 2–4 products: price, specs, features, warranty, highlighted differences, best match for your needs
- ⭐ Recommendations by budget, requirements, features and brand, each with a reason
- 📄 Product details page
- 🌐 Web search for products outside the catalogue (labelled **external / unverified**, with links)
- 🛠️ Add / edit / delete products and import/export CSV (the search index refreshes automatically)
- ℹ️ Status page showing which AI/search backends are active

## 13. Installation (Windows + VS Code)
1. Install **Python 3.11 or 3.12** from python.org. Tick **"Add Python to PATH"**.
2. Open the project folder in VS Code (**File → Open Folder → retail_product_chatbot**).
3. Open the terminal (**Terminal → New Terminal**, PowerShell) and run:
```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
If PowerShell blocks activation, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
In VS Code press `Ctrl+Shift+P` → **Python: Select Interpreter** → choose the `venv` one.

## 14. Running the app
```powershell
copy .env.example .env      # then edit .env (see next section)
streamlit run app.py
```
The browser opens at http://localhost:8501. **The first start downloads the ~90 MB embedding model**, so it takes a minute.

## 15. API configuration
Edit `.env` (never commit it; `.gitignore` already excludes it):
```
GEMINI_API_KEY=...   # free key: https://aistudio.google.com/apikey
TAVILY_API_KEY=...   # free key: https://app.tavily.com
```
Restart the app after editing. The sidebar shows ✅ or ⚠️ for each service.
Keys are read on the server only and are never sent to the browser.
Rate limits and errors show a friendly message instead of crashing.

## 16. Testing
```powershell
pytest                       # everything (about 120 tests, ~15 s, no internet or API keys needed)
pytest tests/test_product_search.py -v
pytest tests/test_ui.py -v   # clicks real buttons in a headless Streamlit app
```
Tests use an in-memory database, an offline embedder and fake LLM / Tavily clients.

| File | Covers |
|---|---|
| `test_product_search.py` | search by name/brand/category/spec, price filters, sorting, cheapest, sentence parsing, unknown products |
| `test_comparator.py` | table, differences, warranty, best match, errors |
| `test_recommendations.py` | budget, features, brand, explanations, custom strategy |
| `test_database.py` | add/update/delete, import/export, SQL injection, history |
| `test_rag.py` | indexing, retrieval, filters, irrelevant queries, chunking, embedder fallback |
| `test_external_search.py` | trusted-price rule, missing key, rate limit, bad key, retries, no results |
| `test_chatbot.py` | intents, follow-ups, history, LLM failure fallback, no-hallucination behaviour, query variants |
| `test_ui.py` | every page loads, Clear chat, New conversation, forms, validation messages |

### What was and was not verified
Tested automatically: everything above, plus a real Streamlit server start. **Not tested against live services:**
the real Gemini and Tavily APIs and the real `all-MiniLM-L6-v2` download (these need your keys and internet).
They are tested through fakes, so test them yourself once with your keys and report any problem.

## 17. Limitations
- Catalogue data is sample data; prices are not live.
- Web search covers only what Tavily can find. It does **not** search every product in the world, snippets can be incomplete or old, and prices are shown only from a short list of trusted retailer/manufacturer domains.
- Intent detection is rule-based (regular expressions and word lists), so unusual phrasing can be misread.
- The `HashingEmbedder` fallback is much weaker than the real model.
- Free API tiers have limits.
- One chatbot per browser session; there are no user accounts.

## 18. Future enhancements
- Let the LLM choose the tool (function calling) instead of regex intent detection.
- Cross-encoder re-ranking and evaluation of retrieval quality.
- Real product-feed integration (a retailer API) for live prices.
- User accounts, wishlist and price alerts.
- Streaming answers, voice input, Docker deployment.

## Project structure
```
retail_product_chatbot/
├── app.py                  # Streamlit UI
├── requirements.txt  .env.example  .gitignore  pytest.ini  README.md  INTERVIEW_PREP.md
├── data/retail_products.csv   data/docs/*.md
├── database/db_manager.py
├── models/product.py
├── services/  product_search.py  embedding_service.py  rag_pipeline.py  ai_chatbot.py
│              recommendation_engine.py  product_comparator.py  external_search.py
├── utils/     config.py  helpers.py
└── tests/     test_*.py  conftest.py  fakes.py
```

## Troubleshooting
| Problem | Fix |
|---|---|
| `streamlit` not recognised | Activate the venv first (`venv\Scripts\activate`) |
| Sidebar shows "hashing fallback" | The model could not download; check internet, then delete the `chroma_store` folder and restart |
| "AI model is not configured" | Add `GEMINI_API_KEY` to `.env` and restart |
| Install fails on Python 3.13 | Use Python 3.11 or 3.12 |
| Data looks stale after editing the CSV | Delete `database/retail.db` and `chroma_store/`, restart |
