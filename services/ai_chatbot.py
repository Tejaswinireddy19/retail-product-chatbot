"""The AI chatbot: understands a question, gathers facts, and asks the LLM to answer from them.

Flow for every user message
---------------------------
1. Detect the intent (compare / recommend / search / product question / general).
2. Gather FACTS: structured database search + RAG retrieval (+ web search when needed).
3. Build a prompt that contains ONLY those facts and strict rules ("do not invent").
4. Ask the LLM (Google Gemini). If the LLM is not configured or fails, a rule-based
   answer is built from the same facts, so the app never crashes or makes things up.
5. Keep the conversation history so follow-up questions work ("which one is cheaper?").

OOP concepts shown here
-----------------------
* Abstraction  : LLMClient is an abstract interface; GeminiClient implements it.
* Polymorphism : AIChatbot works with ANY LLMClient (tests use a fake one).
* Encapsulation: conversation state is private to the chatbot object.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional

from models.product import ExternalProduct, Product
from services.external_search import ExternalProductSearch, ExternalSearchResult
from services.product_comparator import ProductComparator
from services.product_search import ProductSearch
from services.rag_pipeline import RAGPipeline, RetrievedChunk
from services.recommendation_engine import RecommendationEngine, UserPreferences
from utils.helpers import format_price, requirement_groups, specs_to_text


# --------------------------------------------------------------------------- LLM
class LLMError(Exception):
    """Raised when the language model cannot answer. Message is user-safe."""


class LLMClient(ABC):
    @abstractmethod
    def generate(self, system_prompt: str, history: List[dict], user_prompt: str) -> str:
        """Return the model's answer text."""


class GeminiClient(LLMClient):
    """Google Gemini through the official `google-genai` SDK (free tier available)."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash"):
        self._api_key = api_key
        self._model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def generate(self, system_prompt: str, history: List[dict], user_prompt: str) -> str:
        try:
            from google.genai import types

            contents = []
            for turn in history:
                role = "user" if turn["role"] == "user" else "model"
                contents.append(types.Content(role=role, parts=[types.Part(text=turn["content"])]))
            contents.append(types.Content(role="user", parts=[types.Part(text=user_prompt)]))
            response = self._get_client().models.generate_content(
                model=self._model,
                contents=contents,
                config=types.GenerateContentConfig(system_instruction=system_prompt, temperature=0.2),
            )
            text = (response.text or "").strip()
            if not text:
                raise LLMError("The AI model returned an empty answer.")
            return text
        except LLMError:
            raise
        except Exception as exc:
            label = f"{type(exc).__name__} {exc}".lower()
            if "429" in label or "quota" in label or "resource_exhausted" in label or "rate" in label:
                raise LLMError("The AI model rate limit was reached. Please wait a minute and try again.") from exc
            if "api key" in label or "401" in label or "403" in label or "permission" in label or "invalid" in label:
                raise LLMError("The Gemini API key was rejected. Check GEMINI_API_KEY in your .env file.") from exc
            raise LLMError("The AI model is temporarily unavailable.") from exc


SYSTEM_PROMPT = """You are a helpful retail product assistant for an electronics store.

STRICT RULES
1. Answer ONLY from the CONTEXT provided in the user's message. The context contains facts from
   the store's LOCAL CATALOGUE (sample demonstration data) and, sometimes, EXTERNAL WEB RESULTS.
2. NEVER invent product names, specifications, prices, warranty or availability. If the context
   does not contain the answer, say clearly that you do not have that information.
3. Local catalogue prices are SAMPLE demonstration prices, not live market prices. Say so when giving a price.
4. Clearly separate sources: label facts as "Local catalogue" or "Web (unverified)". For web facts,
   mention the source link. Never present a web price unless the context states it explicitly.
5. Use the conversation history to understand follow-up questions (e.g. "which one is cheaper?").
6. Be concise and friendly. Use short bullet points or a small table when comparing."""


@dataclass
class ChatResponse:
    text: str
    intent: str = "general"
    products: List[Product] = field(default_factory=list)
    external: Optional[ExternalSearchResult] = None
    chunks: List[RetrievedChunk] = field(default_factory=list)
    used_llm: bool = False
    notice: str = ""         # e.g. "LLM unavailable, showing catalogue facts"


FOLLOW_UP_WORDS = re.compile(
    r"\b(it|its|this|that|these|those|them|they|the first|the second|the third|the cheaper|"
    r"the other|former|latter|which one|that one|this one|same)\b", re.I)
COMPARE_WORDS = re.compile(r"\b(compare|comparison|versus|vs\.?|difference between|differences between|better than)\b", re.I)
RECOMMEND_WORDS = re.compile(r"\b(recommend|suggest|suggestion|which should i|what should i buy|best for|which is best|"
                             r"which one should|help me choose|help me pick|good for)\b", re.I)
WEB_WORDS = re.compile(r"\b(search (the )?(web|online|internet)|look (it )?up online|on the web|online|"
                       r"latest|newest|just launched|release date|upcoming|reviews?)\b", re.I)
POLICY_WORDS = re.compile(r"\b(return|returns|refund|replacement|replace|warranty policy|delivery|shipping|policy|policies|"
                          r"how much ram|which processor|what is anc|how to choose|buying guide)\b", re.I)
SEARCH_WORDS = re.compile(r"\b(show|list|find|search|under|below|above|over|between|cheapest|costliest|"
                          r"most expensive|lowest|highest|budget|do you have|available)\b", re.I)


class AIChatbot:
    def __init__(self, search: ProductSearch, comparator: ProductComparator,
                 recommender: RecommendationEngine, rag: RAGPipeline,
                 external: Optional[ExternalProductSearch] = None,
                 llm: Optional[LLMClient] = None, currency: str = "₹",
                 top_k: int = 5, max_history_turns: int = 6):
        self._search = search
        self._comparator = comparator
        self._recommender = recommender
        self._rag = rag
        self._external = external
        self._llm = llm
        self._currency = currency
        self._top_k = top_k
        self._max_turns = max_history_turns
        self._history: List[dict] = []
        self._last_products: List[Product] = []
        self._pending_recs: list = []

    # ------------------------------------------------------------ conversation
    @property
    def history(self) -> List[dict]:
        return list(self._history)

    def clear(self) -> None:
        self._history = []
        self._last_products = []

    def load_history(self, messages: List[dict]) -> None:
        self._history = [m for m in messages if m.get("role") in ("user", "assistant")]

    # --------------------------------------------------------------- main entry
    def respond(self, user_message: str) -> ChatResponse:
        message = (user_message or "").strip()
        if not message:
            return ChatResponse("Please type a question about a product, for example: "
                                "\"Show phones under 20000\" or \"Compare <product A> and <product B>\".")

        intent = self.detect_intent(message)
        response = self._gather(message, intent)
        response.text = self._answer(message, response)
        self._remember(message, response)
        return response

    # ------------------------------------------------------------------ intents
    def detect_intent(self, message: str) -> str:
        mentioned = self._search.find_mentioned(message)
        if COMPARE_WORDS.search(message):
            return "compare"
        if RECOMMEND_WORDS.search(message):
            return "recommend"
        if WEB_WORDS.search(message) and not self._looks_like_catalogue_listing(message):
            return "web"
        if mentioned:
            return "product_info"
        if POLICY_WORDS.search(message):
            return "knowledge"
        if SEARCH_WORDS.search(message) or self._parsed_has_filters(message):
            return "search"
        if FOLLOW_UP_WORDS.search(message) and self._last_products:
            return "follow_up"
        return "general"

    def _parsed_has_filters(self, message: str) -> bool:
        p = self._search.parse_query(message)
        return bool(p.category or p.brand or p.min_price is not None or p.max_price is not None)

    def _looks_like_catalogue_listing(self, message: str) -> bool:
        p = self._search.parse_query(message)
        return bool(p.category and (p.min_price is not None or p.max_price is not None or p.wants_cheapest))

    # ----------------------------------------------------------- fact gathering
    def _gather(self, message: str, intent: str) -> ChatResponse:
        resp = ChatResponse(text="", intent=intent)
        mentioned = self._search.find_mentioned(message)

        if intent == "compare":
            products = mentioned if len(mentioned) >= 2 else (mentioned + self._last_products)[:4]
            # drop duplicates, keep order
            unique: List[Product] = []
            for p in products:
                if all(p.name != u.name for u in unique):
                    unique.append(p)
            products = unique
            resp.products = products
            if len(products) < 2:
                resp.intent = "compare_missing"
                resp.notice = "Fewer than two catalogue products were recognised."
                if self._external and self._external.available and mentioned == []:
                    resp.external = self._external.search(self._strip_command_words(message))
        elif intent == "recommend":
            prefs = self._preferences_from(message)
            recs = self._recommender.recommend(prefs, top_n=4)
            resp.products = [r.product for r in recs]
            resp.chunks = []
            self._pending_recs = recs
        elif intent == "web":
            resp.products = mentioned
            if self._external is not None:
                resp.external = self._external.search(self._strip_command_words(message))
        elif intent == "product_info":
            resp.products = mentioned
            resp.chunks = self._rag.retrieve(message, self._top_k)
        elif intent == "search":
            resp.products = self._search.smart_search(message, limit=8)
            resp.chunks = self._rag.retrieve(message, 3, kind="document")
        elif intent == "knowledge":
            resp.chunks = self._rag.retrieve(message, 3, kind="document")
        elif intent == "follow_up":
            resp.products = list(self._last_products)
            resp.chunks = self._rag.retrieve(message, 3)
        else:  # general: semantic retrieval decides what is relevant
            resp.chunks = self._rag.retrieve(message, self._top_k)
            resp.products = [self._search.get_by_name(c.source) for c in resp.chunks if c.kind == "product"]
            resp.products = [p for p in resp.products if p]
            # unknown product-looking question -> try the web if available
            if not resp.chunks and self._external is not None and self._external.available \
                    and self._looks_like_product_question(message):
                resp.external = self._external.search(self._strip_command_words(message))
        return resp

    @staticmethod
    def _looks_like_product_question(message: str) -> bool:
        return bool(re.search(r"\d|\b(phone|laptop|watch|tablet|headphone|earbud|pro|max|ultra|plus)\b", message, re.I))

    @staticmethod
    def _strip_command_words(message: str) -> str:
        cleaned = re.sub(r"\b(please|search|the|web|online|internet|for|look up|tell me about|about|what is|whats|"
                         r"what's|latest|on)\b", " ", message, flags=re.I)
        return " ".join(cleaned.split()) or message

    def _preferences_from(self, message: str) -> UserPreferences:
        parsed = self._search.parse_query(message)
        category = parsed.category
        if not category and self._last_products:
            category = self._last_products[0].category
        brands = [parsed.brand] if parsed.brand else []
        requirements = " ".join(parsed.keywords)
        return UserPreferences(budget_min=parsed.min_price, budget_max=parsed.max_price,
                               category=category, brands=brands, requirements=requirements)

    # ------------------------------------------------------------------ context
    def _facts_for_prompt(self, resp: ChatResponse, message: str) -> str:
        blocks = []
        if resp.intent == "compare" and len(resp.products) >= 2:
            result = self._comparator.compare(resp.products, requirements=self._requirements_in(message))
            blocks.append("LOCAL CATALOGUE - COMPARISON TABLE (sample data):\n" + result.table.to_string())
            blocks.append("LOCAL CATALOGUE - FACTS:\n- " + "\n- ".join(result.summary))
            if result.explanation:
                blocks.append("REQUIREMENT MATCH: " + result.explanation)
        elif resp.products:
            title = "LOCAL CATALOGUE PRODUCTS (sample data, sample prices)"
            if resp.intent == "recommend" and self._pending_recs:
                lines = [f"- {r.product.to_document()}\n  Why it fits: {r.explanation}" for r in self._pending_recs]
                blocks.append(f"{title} - RANKED RECOMMENDATIONS:\n" + "\n".join(lines))
            else:
                blocks.append(f"{title}:\n" + "\n".join(f"- {p.to_document()}" for p in resp.products[:8]))
        extra = [c for c in resp.chunks if c.kind == "document" or c.source not in {p.name for p in resp.products}]
        if extra:
            blocks.append("LOCAL KNOWLEDGE BASE EXCERPTS:\n" + "\n".join(f"- [{c.source}] {c.text}" for c in extra[:4]))
        if resp.external is not None:
            if resp.external.ok:
                lines = [f"- {e.name}: {e.description} | price: {e.price_text or 'not verified'} | source: {e.source_url}"
                         for e in resp.external.products]
                blocks.append("EXTERNAL WEB RESULTS (unverified, from Tavily search):\n" + "\n".join(lines))
            else:
                blocks.append(f"EXTERNAL WEB SEARCH: no usable results. Reason: {resp.external.error}")
        if not blocks:
            blocks.append("NO RELEVANT INFORMATION WAS FOUND in the catalogue or knowledge base.")
        return "\n\n".join(blocks)

    @staticmethod
    def _requirements_in(message: str) -> str:
        m = re.search(r"\b(?:for|needs?|requirements?|want|with|best for)\b(.*)$", message, re.I)
        return m.group(1) if m else ""

    # ------------------------------------------------------------------ answer
    def _answer(self, message: str, resp: ChatResponse) -> str:
        facts = self._facts_for_prompt(resp, message)
        no_info = facts.startswith("NO RELEVANT INFORMATION")
        if self._llm is None:
            resp.notice = resp.notice or "AI model is not configured (add GEMINI_API_KEY). Showing catalogue facts directly."
            return self._fallback_answer(message, resp)
        if no_info and resp.intent in ("general", "compare_missing"):
            return self._not_found_message(message, resp)

        prompt = f"CONTEXT:\n{facts}\n\nUSER QUESTION: {message}\n\nAnswer using only the CONTEXT above."
        history = self._history[-(self._max_turns * 2):]
        try:
            resp.used_llm = True
            return self._llm.generate(SYSTEM_PROMPT, history, prompt)
        except LLMError as exc:
            resp.used_llm = False
            resp.notice = f"{exc} Showing catalogue facts directly instead."
            return self._fallback_answer(message, resp)

    def _not_found_message(self, message: str, resp: ChatResponse) -> str:
        msg = ("I could not find reliable information about that in the local catalogue or knowledge base, "
               "so I won't guess.")
        if resp.external is not None and resp.external.error:
            msg += f" Web search note: {resp.external.error}"
        elif self._external is None or not self._external.available:
            msg += " Web search is not configured, so I cannot look beyond the local catalogue."
        msg += " You can try rephrasing, or ask me to search the web for the exact product name."
        return msg

    # --------------------------------------------------------- offline fallback
    def _fallback_answer(self, message: str, resp: ChatResponse) -> str:
        cur = self._currency
        lines: List[str] = []
        if resp.intent == "compare" and len(resp.products) >= 2:
            result = self._comparator.compare(resp.products, self._requirements_in(message))
            lines.append("**Comparison (local catalogue, sample prices):**")
            lines += [f"- {s}" for s in result.summary]
            if result.explanation:
                lines.append(f"- {result.explanation}")
            lines.append("\nSee the table below for the full specification comparison.")
        elif resp.intent == "recommend" and self._pending_recs:
            lines.append("**Recommended from the local catalogue (sample prices):**")
            for r in self._pending_recs:
                lines.append(f"- **{r.product.name}** - {format_price(r.product.price, cur)}. {r.explanation}")
        elif resp.products:
            lines.append(f"**Found {len(resp.products)} matching product(s) in the local catalogue (sample prices):**")
            for p in resp.products[:6]:
                lines.append(f"- **{p.name}** ({p.brand}) - {format_price(p.price, cur)} | {specs_to_text(p.specifications)[:140]}")
        if resp.intent == "follow_up" and resp.products and re.search(r"cheap|expensive|price|cost|costly", message, re.I):
            low = min(resp.products, key=lambda p: p.price)
            high = max(resp.products, key=lambda p: p.price)
            lines.insert(0, f"Among the products we were just discussing, **{low.name}** is the cheapest "
                            f"({format_price(low.price, cur)}) and **{high.name}** is the most expensive "
                            f"({format_price(high.price, cur)}).\n")
        for c in [c for c in resp.chunks if c.kind == "document"][: (2 if resp.intent == "knowledge" else 1)]:
            lines.append(f"- From {c.source}: {' '.join(c.text.split())[:400]}")
        if resp.external is not None:
            if resp.external.ok:
                lines.append("\n**Web results (not verified, check the sources):**")
                for e in resp.external.products[:4]:
                    price = e.price_text or "price not verified"
                    lines.append(f"- [{e.name}]({e.source_url}) - {price}. {e.description[:160]}")
            else:
                lines.append(f"\nWeb search: {resp.external.error}")
        if not lines:
            return self._not_found_message(message, resp)
        return "\n".join(lines)

    # ------------------------------------------------------------------ memory
    def _remember(self, message: str, resp: ChatResponse) -> None:
        self._history.append({"role": "user", "content": message})
        self._history.append({"role": "assistant", "content": resp.text})
        self._history = self._history[-(self._max_turns * 2 * 2):]
        if resp.products:
            self._last_products = list(resp.products)
        self._pending_recs = []
