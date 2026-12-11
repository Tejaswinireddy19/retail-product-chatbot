# Interview Preparation Guide

## 1. Project explanation (simple)
"I built a retail assistant that answers product questions. Instead of letting an LLM guess, it first
**retrieves facts**: from a SQLite catalogue and from a vector database, and optionally from the web. Then the LLM writes
the answer using **only** those facts. If it finds nothing, it says it does not know."

## 2. Two-minute introduction (say this)
"Hello, I'm [Name], a final-year ECE student. My project is an AI-powered smart retail product assistant in Python.
Users chat with it to search products, filter by price, compare products and get recommendations.

The key problem I solved is hallucination. LLMs can invent specifications and prices, so I used RAG. Product data
lives in SQLite. Each product and some buying guides are converted to text, embedded with a Sentence Transformers model,
and stored in ChromaDB. When a user asks a question, the system detects the intent, retrieves the most relevant facts,
and sends only those to Gemini with strict rules: never invent, label sample prices, say 'I don't know' when unsure.

For products outside my 112-item sample catalogue, I added web search through the Tavily API. Those results are labelled
external and unverified, show source links, and a price is displayed only if it comes from a trusted retailer domain.

The code uses OOP: a `Product` class with validation, a strategy pattern for recommendations, an abstract LLM interface so the model
can be swapped, and dependency injection so I could test with fake APIs. I wrote about 120 pytest tests, including UI tests.
If the API fails or hits a rate limit, the app falls back to database facts instead of crashing."

## 3. Five-minute live demo script
| Time | Do | Say |
|---|---|---|
| 0:00 | Show the **About / Status** page | "Everything runs locally except Gemini and Tavily. Sidebar shows what is active." |
| 0:30 | Chat: `Show Samsung phones under 20000` | "It parsed brand, category and budget from the sentence. No product names are hard-coded." |
| 1:15 | Chat: `which one is cheaper?` | "Follow-up question: it remembers the last products." |
| 1:45 | Chat: `Compare Galaxy Prime S 256GB and Pixel-class Pro XL 256GB` | "Table with differing rows highlighted, plus a summary." |
| 2:30 | **Recommendations** page: Laptops, budget 80000, "gaming" | "Each result has a reason. It is a strategy pattern: feature, brand, budget and value rules." |
| 3:15 | Chat: `blorp zzz quantum` | "Unknown product: it refuses to guess and does not even call the LLM." |
| 3:45 | Chat: `search the web for Samsung Galaxy S24 Ultra` | "External results are labelled unverified, with links. Prices only from trusted domains." |
| 4:30 | **Manage Products**: add a product, then ask the chatbot about it | "The index refreshes automatically, with no code change." |
| 4:50 | Run `pytest` in the terminal | "About 120 tests pass without internet or keys." |

Tip: do a dry run first, and keep the API keys in `.env`, never on screen.

## 4. Architecture explanation
Layers: **UI** (`app.py`) → **orchestrator** (`AIChatbot`) → **services** (search, RAG, recommend, compare, external) →
**storage** (SQLite, ChromaDB). Each service has one job. The chatbot depends on abstractions (`LLMClient`), not on Gemini directly.

## 5. Explanation of every major file
| File | What it does |
|---|---|
| `app.py` | Streamlit pages; builds all services once with `@st.cache_resource`; keeps chat state in `st.session_state` |
| `utils/config.py` | Reads `.env` into an immutable `Settings` dataclass |
| `utils/helpers.py` | Price parser ("under 20k"), text helpers, chunking, requirement keyword groups |
| `models/product.py` | `Product` (validated price, `to_document`) and `ExternalProduct` subclass |
| `database/db_manager.py` | All SQL: CRUD, search, CSV import/export, conversation history |
| `services/product_search.py` | Filters, ranking, sentence → (category, brand, budget, sort), product-name detection |
| `services/product_comparator.py` | DataFrame comparison, differences, summary, best match |
| `services/recommendation_engine.py` | Strategy-pattern scoring + explanations |
| `services/embedding_service.py` | Sentence-Transformers embedder, offline fallback, facade |
| `services/rag_pipeline.py` | Documents → chunks → embeddings → ChromaDB → hybrid retrieval |
| `services/external_search.py` | Tavily calls, retry, rate-limit handling, trusted-price rule |
| `services/ai_chatbot.py` | Intent detection, fact gathering, prompt building, LLM call, fallback, memory |
| `tests/` | Pytest suite with fakes |

## 6. Python questions
1. **List vs tuple vs set vs dict?** List: ordered, mutable. Tuple: ordered, immutable. Set: unique, unordered. Dict: key→value.
2. **What is a decorator?** A function that wraps another. I used `@property`, `@dataclass`, `@st.cache_resource`, `@abstractmethod`, `@contextmanager`.
3. **`is` vs `==`?** `==` compares values; `is` compares identity.
4. **What is a context manager?** `with` handles setup/cleanup. My `_connect()` commits, rolls back on error and closes the connection.
5. **What is a generator?** A function using `yield` that produces values lazily.
6. **Mutable default argument trap?** `def f(x=[])` shares one list. I use `None` then create the list (see `Product.__init__`).
7. **`*args`/`**kwargs`?** Variable positional/keyword arguments.
8. **List comprehension?** `[p for p in products if p.price < 100]`.
9. **Why use type hints?** Readability and tooling; not enforced at runtime.
10. **What is the GIL?** Only one thread runs Python bytecode at a time; it matters for CPU-bound threads.
11. **Exceptions:** `try/except/finally`; I define custom exceptions (`ExternalSearchError`, `LLMError`).
12. **Virtual environment?** An isolated set of packages per project.

## 7. OOP questions
1. **Four pillars?** Encapsulation (validated `price` property), abstraction (`LLMClient`, `ScoringStrategy`), inheritance (`ExternalProduct(Product)`), polymorphism (engine calls `.score()` on any strategy).
2. **Composition vs inheritance?** `AIChatbot` *has* a search, RAG and comparator (composition). I used inheritance only where "is-a" is true.
3. **What is an abstract class?** A class with `@abstractmethod`s that cannot be instantiated.
4. **Strategy pattern?** Interchangeable algorithms behind one interface. Recommendations use it.
5. **Dependency injection?** Pass collaborators in the constructor. That is how tests inject a fake LLM and fake Tavily.
6. **Single Responsibility?** `ProductComparator` only compares; `ProductDatabase` only talks to SQLite.
7. **`__repr__` vs `__str__`?** `__repr__` is for developers/debugging.
8. **`@classmethod` vs `@staticmethod`?** Class method gets `cls` (`Product.from_dict`); static method gets neither.
9. **Why define `__eq__` and `__hash__` together?** Equal objects must have equal hashes.
10. **Dataclass?** Auto-generates `__init__` etc. (`Settings`, `ParsedQuery`, `Recommendation`).

## 8. AI / ML questions
1. **AI vs ML vs DL?** AI is the broad field; ML learns from data; DL uses neural networks.
2. **What is an embedding?** A vector that represents meaning, so similar texts are close together.
3. **Cosine similarity?** Angle between vectors; 1 means same direction.
4. **Overfitting?** The model memorises training data and fails on new data; fix with more data, regularisation, validation.
5. **Precision vs recall?** Precision: of the results I returned, how many were right. Recall: of all right ones, how many I returned.
6. **Train/validation/test split?** Train to learn, validation to tune, test for a final unbiased score.
7. **What is a transformer?** A neural network using self-attention; the base of modern LLMs and Sentence-BERT.
8. **Why a small model like MiniLM?** Fast on CPU, 384 dimensions, free; good quality for short text.
9. **How would you evaluate your retrieval?** Build questions with known answers, measure recall@k and MRR.
10. **Is your recommender machine learning?** No. It is a transparent rule-based scoring system (explainable by design). With purchase data I'd use collaborative filtering.

## 9. RAG and LLM questions
1. **What is RAG and why use it?** Retrieve relevant text, put it in the prompt, then generate. It reduces hallucination, uses private/current data, and avoids retraining.
2. **Why chunk documents?** Embeddings work best on focused text, and prompts have limits. Overlap keeps sentences from being cut off.
3. **Why hybrid retrieval?** Embeddings handle paraphrase; keywords catch exact tokens like "RTX". I blend 70/30.
4. **How do you stop hallucination?** Strict system prompt, only retrieved context, low temperature (0.2), refusing to call the LLM when no context exists, labelling sources, and tests for it.
5. **What is temperature?** Randomness of sampling. Low means more deterministic.
6. **What is a context window?** Max tokens the model can read. I limit history and retrieved chunks.
7. **What is prompt injection?** Malicious text in retrieved data or user input trying to override instructions. Mitigation: treat retrieved text as data, keep rules in the system prompt, restrict tools.
8. **RAG vs fine-tuning?** RAG injects knowledge at query time (cheap, updatable). Fine-tuning changes behaviour/style.
9. **Vector DB vs SQL?** Vector DB finds nearest meaning; SQL finds exact structured matches. I use both.
10. **Why ChromaDB over FAISS?** Persistent and metadata filtering out of the box. FAISS is a faster pure index library but needs more code for storage.
11. **How do you handle follow-ups?** Chat history goes to the LLM, and the bot remembers the last products shown.

## 10. Database questions
1. **Why SQLite?** Zero setup, file-based, ideal for a local app. For many concurrent users I'd use PostgreSQL.
2. **What is SQL injection and how do you prevent it?** Malicious SQL via input. Use parameterised queries (`?`). A test checks `'; DROP TABLE products; --`.
3. **Primary key vs unique?** Primary key identifies a row; unique prevents duplicates (`product_id`).
4. **What is a transaction?** A group of statements that commit or roll back together.
5. **Why a `CHECK (price >= 0)`?** Database-level protection even if app validation is bypassed.
6. **Index?** A structure that speeds lookups; I'd index `category`, `brand` and `price` on a bigger catalogue.
7. **Normalisation?** Removing redundancy. Specs are stored as text for simplicity; a larger system would use a specs table.

## 11. API questions
1. **REST?** Stateless HTTP resources and verbs (GET/POST).
2. **Status codes?** 200 OK, 400 bad request, 401/403 auth, 429 rate limit, 5xx server errors.
3. **Rate limiting handling?** Detect 429, show a friendly message, don't retry blindly. Transient errors get a retry with delay.
4. **How do you keep keys safe?** Environment variables, `.env` in `.gitignore`, server-side only, `.env.example` committed.
5. **Why wrap the API in a class?** One place for retries and errors, and easy to fake in tests.
6. **What is timeout/retry/backoff?** Don't wait forever; try again a limited number of times with growing delay.

## 12. Project-specific questions (with short answers)
1. **How do you avoid hard-coded product names?** Categories, brands and names are read from the database at query time; `find_mentioned()` matches words against the DB.
2. **How does "under 20k" work?** `extract_price_constraints()` uses regex for under/above/between and k/lakh units.
3. **What if the LLM is down?** Fallback builds an answer from the same facts and shows a notice.
4. **How do you trust web prices?** Only from an allow-list of retailer/manufacturer domains; otherwise "price not verified". Tested, including look-alike domains.
5. **Why did "noise cancellation" not return the brand Noise?** The parser skips a brand match followed by "cancel...", and specs valued "None" are excluded from search text. These came from real test failures.
6. **How does the index stay fresh?** A hash of all documents is stored; any product change triggers a rebuild.
7. **Biggest limitation?** Rule-based intent detection. Next step: LLM function calling.
8. **How is it tested without internet?** Fake LLM, fake Tavily, offline hashing embedder, in-memory SQLite.
9. **What did you not test live?** The real Gemini/Tavily/model download. Be honest about this.
10. **How would you scale it?** PostgreSQL, a hosted vector DB, caching, async calls, containerised deployment.

## 13. Practical coding exercises
1. Reverse a string / check palindrome.
2. Count word frequency in a sentence (use `collections.Counter`).
3. Find the second-largest number in a list.
4. Parse `"RAM: 8GB; Storage: 128GB"` into a dict (see `parse_specs`).
5. Write `cosine_similarity(a, b)` without libraries:
```python
import math
def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0
```
6. Convert `"under 20k"` to 20000 (extend the regex to handle "lakh").
7. Write a function that returns the cheapest product per category using a dict.
8. SQL: average price per category; products above the category average (subquery).
9. Add a new `ScoringStrategy` that prefers products with a long warranty and write a test for it.
10. Write a pytest test with a fake API client that raises an error.

## 14. Honest talking points (shows maturity)
- The catalogue is sample data and I said so everywhere in the UI.
- I tested external services through fakes and I'm clear about what that means.
- I found and fixed real bugs through tests (the `seen` variable bug, "None" specs matching, filler words leaking into keywords).
