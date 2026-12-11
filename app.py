"""AI-Powered Smart Retail Product Assistant - Streamlit app.

Run with:   streamlit run app.py
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import List, Optional

import pandas as pd
import streamlit as st

from database.db_manager import ProductDatabase
from models.product import Product
from services.ai_chatbot import AIChatbot, GeminiClient
from services.embedding_service import EmbeddingService
from services.external_search import ExternalProductSearch
from services.product_comparator import ProductComparator
from services.product_search import ProductSearch
from services.rag_pipeline import RAGPipeline
from services.recommendation_engine import RecommendationEngine, UserPreferences
from utils.config import get_settings
from utils.helpers import format_price, parse_semicolon_list, parse_specs, specs_to_text

SETTINGS = get_settings()
CUR = SETTINGS.currency
SAMPLE_NOTE = "Prices and specifications in the local catalogue are **sample demonstration data**, not verified current market prices."

st.set_page_config(page_title="Smart Retail Product Assistant", page_icon="🛍️", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1200px;}
      .hero {padding: 1.2rem 1.5rem; border-radius: 14px; margin-bottom: 1rem;
             background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%); color: white;}
      .hero h1 {margin: 0; font-size: 1.8rem; color: white;}
      .hero p {margin: .3rem 0 0 0; opacity: .92;}
      .tag {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.78rem;
            font-weight:600; margin-right:6px;}
      .tag-local {background:#dcfce7; color:#166534;}
      .tag-web {background:#fef3c7; color:#92400e;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- services
@dataclass
class Services:
    db: ProductDatabase
    search: ProductSearch
    comparator: ProductComparator
    recommender: RecommendationEngine
    embedder: EmbeddingService
    rag: RAGPipeline
    external: ExternalProductSearch
    llm: Optional[GeminiClient]
    index_size: int


@st.cache_resource(show_spinner="Loading catalogue and AI models (the first run downloads ~90 MB)...")
def load_services() -> Services:
    db = ProductDatabase(SETTINGS.db_path)
    db.seed_if_empty(SETTINGS.csv_path)
    embedder = EmbeddingService(SETTINGS.embedding_model)
    rag = RAGPipeline(embedder, persist_dir=SETTINGS.chroma_dir,
                      chunk_size=SETTINGS.chunk_size, chunk_overlap=SETTINGS.chunk_overlap)
    size = rag.build_index(db.get_all_products(), SETTINGS.docs_dir)
    llm = GeminiClient(SETTINGS.gemini_api_key, SETTINGS.gemini_model) if SETTINGS.has_llm_key else None
    return Services(
        db=db, search=ProductSearch(db), comparator=ProductComparator(CUR),
        recommender=RecommendationEngine(db, CUR), embedder=embedder, rag=rag,
        external=ExternalProductSearch(SETTINGS.tavily_api_key), llm=llm, index_size=size,
    )


def new_bot(sv: Services) -> AIChatbot:
    return AIChatbot(sv.search, sv.comparator, sv.recommender, sv.rag, sv.external, sv.llm,
                     currency=CUR, top_k=SETTINGS.rag_top_k, max_history_turns=SETTINGS.max_history_turns)


def reindex(sv: Services) -> None:
    sv.index_size = sv.rag.build_index(sv.db.get_all_products(), SETTINGS.docs_dir, force=True)


def products_frame(products: List[Product]) -> pd.DataFrame:
    return pd.DataFrame([{
        "Name": p.name, "Brand": p.brand, "Category": p.category, "Price": p.price,
        "Warranty": p.warranty_text,
        "Key specs": "; ".join(f"{k}: {v}" for k, v in list(p.specifications.items())[:3]),
    } for p in products])


def show_products(products: List[Product], key: str) -> None:
    if not products:
        st.info("No products match. Try removing a filter or increasing the budget.")
        return
    st.dataframe(
        products_frame(products), hide_index=True, key=key,
        column_config={"Price": st.column_config.NumberColumn("Price (sample)", format=f"{CUR}%d")},
    )


def highlight_rows(table: pd.DataFrame, rows: List[str]):
    def style(row):
        return ["background-color: rgba(250, 204, 21, 0.25)" if row.name in rows else "" for _ in row]
    return table.style.apply(style, axis=1)


def show_external(result) -> None:
    """Render web results, clearly labelled as external and unverified."""
    st.markdown('<span class="tag tag-web">EXTERNAL WEB RESULTS - not verified</span>', unsafe_allow_html=True)
    if result.error:
        st.warning(result.error)
        return
    if result.summary:
        st.caption("Search-engine summary (unverified): " + result.summary)
    for item in result.products:
        with st.container(border=True):
            st.markdown(f"**[{item.name}]({item.source_url})**  \n`{item.source_title}`")
            st.write(item.description)
            if item.price_text:
                st.success(f"Price: {item.price_text}")
            else:
                st.caption("Price not verified (no trusted retailer / manufacturer source found).")
    st.caption("Coverage depends on the Tavily search index; not every product exists online or has "
               "complete specs. Always confirm details on the linked page.")


def show_product_card(p: Product) -> None:
    st.markdown('<span class="tag tag-local">LOCAL CATALOGUE - sample data</span>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Price (sample)", format_price(p.price, CUR))
    c2.metric("Brand", p.brand)
    c3.metric("Warranty", p.warranty_text)
    st.write(p.description)
    left, right = st.columns(2)
    with left:
        st.markdown("**Specifications**")
        st.table(pd.DataFrame({"Specification": list(p.specifications.keys()),
                               "Value": list(p.specifications.values())}))
    with right:
        st.markdown("**Features**")
        for f in p.features:
            st.markdown(f"- {f}")
        st.caption(f"Product ID: {p.product_id} | Source: {p.data_source}")


# ---------------------------------------------------------------------------- pages
def page_chatbot(sv: Services) -> None:
    st.subheader("AI Shopping Assistant")
    st.caption("Ask about products, budgets, comparisons or recommendations. " + SAMPLE_NOTE)

    top = st.columns([1, 1, 4])
    if top[0].button("Clear chat", help="Delete this conversation's messages"):
        sv.db.clear_conversation(st.session_state.session_id)
        st.session_state.messages = []
        st.session_state.bot.clear()
        st.rerun()
    if top[1].button("New conversation", help="Start a fresh conversation (the old one stays saved)"):
        st.session_state.session_id = uuid.uuid4().hex
        st.session_state.messages = []
        st.session_state.bot = new_bot(sv)
        st.rerun()

    if not st.session_state.messages:
        st.markdown("**Try one of these:**")
        examples = ["Show Samsung phones under 20000", "Cheapest laptop in the catalogue",
                    "Recommend a gaming laptop under 80000", "Headphones with noise cancellation under 10000",
                    "Compare Galaxy Prime S 256GB and Pixel-class Pro XL 256GB",
                    "Search the web for Samsung Galaxy S24 Ultra"]
        cols = st.columns(3)
        for i, text in enumerate(examples):
            if cols[i % 3].button(text, key=f"ex{i}"):
                st.session_state.pending_prompt = text
                st.rerun()

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            render_extras(m)

    prompt = st.chat_input("Ask about a product...")
    if st.session_state.get("pending_prompt"):
        prompt = st.session_state.pop("pending_prompt")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        sv.db.save_message(st.session_state.session_id, "user", prompt)
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    resp = st.session_state.bot.respond(prompt)
                    entry = {"role": "assistant", "content": resp.text, "notice": resp.notice,
                             "products": resp.products if resp.intent in ("search", "recommend", "product_info") else [],
                             "external": resp.external, "table": None, "highlight": []}
                    if resp.intent == "compare" and len(resp.products) >= 2:
                        result = sv.comparator.compare(resp.products)
                        entry["table"], entry["highlight"] = result.table, result.differing_rows
                except Exception as exc:  # last line of defence: never show a stack trace to the user
                    entry = {"role": "assistant", "notice": "",
                             "content": f"Sorry, something went wrong while answering ({type(exc).__name__}). "
                                        "Please try rephrasing your question."}
            st.markdown(entry["content"])
            render_extras(entry, key_suffix=str(len(st.session_state.messages)))
        st.session_state.messages.append(entry)
        sv.db.save_message(st.session_state.session_id, "assistant", entry["content"])


def render_extras(m: dict, key_suffix: str = "") -> None:
    if m.get("notice"):
        st.caption(f"ℹ️ {m['notice']}")
    if m.get("table") is not None:
        st.dataframe(highlight_rows(m["table"], m.get("highlight", [])))
        st.caption("Highlighted rows are the ones where the products differ.")
    if m.get("products"):
        with st.expander(f"Products referenced ({len(m['products'])}) - local catalogue"):
            show_products(m["products"], key=f"prod_{id(m)}_{key_suffix}")
    if m.get("external") is not None:
        with st.expander("External web results (unverified)", expanded=True):
            show_external(m["external"])


def page_search(sv: Services) -> None:
    st.subheader("Product Search")
    st.caption(SAMPLE_NOTE)
    with st.form("search_form"):
        c1, c2 = st.columns([3, 1])
        keyword = c1.text_input("Search by name, brand, category or specification",
                                placeholder="e.g. amoled, 16GB RAM, noise cancellation, Sony")
        sort_label = c2.selectbox("Sort by", ["Relevance", "Price: low to high", "Price: high to low"])
        f1, f2 = st.columns(2)
        category = f1.selectbox("Category", ["All"] + sv.db.get_categories())
        brand = f2.selectbox("Brand", ["All"] + sv.db.get_brands())
        all_prices = [p.price for p in sv.search.all_products()] or [0, 1]
        lo, hi = int(min(all_prices)), int(max(all_prices))
        price_range = st.slider(f"Price range ({CUR})", lo, hi, (lo, hi), step=500)
        submitted = st.form_submit_button("Search")
    if not submitted and "last_search" not in st.session_state:
        st.info("Enter a keyword or choose filters, then press **Search**. Leave everything empty to list all products.")
        return
    if submitted:
        sort = {"Relevance": "relevance", "Price: low to high": "price_asc", "Price: high to low": "price_desc"}[sort_label]
        st.session_state.last_search = sv.search.search(
            keyword, category=None if category == "All" else category,
            brand=None if brand == "All" else brand, min_price=price_range[0],
            max_price=price_range[1], sort=sort)
    results = st.session_state.last_search
    st.write(f"**{len(results)} product(s) found**")
    if results:
        cheapest = min(results, key=lambda p: p.price)
        st.caption(f"Lowest priced in these results: **{cheapest.name}** ({format_price(cheapest.price, CUR)})")
    show_products(results, key="search_results")
    if results:
        st.download_button("Download results as CSV", products_frame(results).to_csv(index=False),
                           file_name="search_results.csv", mime="text/csv")


def page_compare(sv: Services) -> None:
    st.subheader("Compare Products")
    st.caption(SAMPLE_NOTE)
    products = sv.search.all_products()
    by_name = {p.name: p for p in products}
    category = st.selectbox("Narrow the list by category (optional)", ["All"] + sv.db.get_categories())
    names = [p.name for p in products if category == "All" or p.category == category]
    chosen = st.multiselect("Choose 2 to 4 products", names, max_selections=4)
    needs = st.text_input("What matters to you? (optional)", placeholder="e.g. gaming, good battery, camera")
    if st.button("Compare selected products"):
        if len(chosen) < 2:
            st.error("Please select at least two products.")
            return
        with st.spinner("Comparing..."):
            result = sv.comparator.compare([by_name[n] for n in chosen], needs)
        st.dataframe(highlight_rows(result.table, result.differing_rows))
        st.caption("Highlighted rows are the ones where the products differ.")
        st.markdown("**Key differences**")
        for line in result.summary:
            st.markdown(f"- {line}")
        if needs.strip():
            st.markdown("**Best match for your needs**")
            (st.success if result.winner else st.info)(result.explanation)


def page_recommend(sv: Services) -> None:
    st.subheader("Smart Recommendations")
    st.caption(SAMPLE_NOTE)
    with st.form("rec_form"):
        c1, c2 = st.columns(2)
        category = c1.selectbox("Category", ["Any"] + sv.db.get_categories())
        brands = c2.multiselect("Preferred brand(s)", sv.db.get_brands())
        b1, b2 = st.columns(2)
        min_budget = b1.number_input(f"Minimum budget ({CUR})", min_value=0, value=0, step=1000)
        max_budget = b2.number_input(f"Maximum budget ({CUR}, 0 = no limit)", min_value=0, value=30000, step=1000)
        needs = st.text_input("Requirements / features", placeholder="e.g. gaming, wireless charging, good camera")
        top_n = st.slider("How many recommendations?", 1, 10, 5)
        go = st.form_submit_button("Recommend")
    if not go:
        return
    prefs = UserPreferences(
        budget_min=min_budget or None, budget_max=max_budget or None,
        category=None if category == "Any" else category, brands=brands, requirements=needs)
    with st.spinner("Finding the best matches..."):
        recs = sv.recommender.recommend(prefs, top_n=top_n)
    if not recs:
        st.warning(sv.recommender.no_result_message(prefs))
        return
    for rank, r in enumerate(recs, 1):
        with st.container(border=True):
            st.markdown(f"**{rank}. {r.product.name}** - {format_price(r.product.price, CUR)} "
                        f"(match score {r.score:.0%})")
            st.write(r.explanation or "A solid all-round option in this category.")
            st.caption("; ".join(f"{k}: {v}" for k, v in list(r.product.specifications.items())[:4]))


def page_details(sv: Services) -> None:
    st.subheader("Product Details")
    products = sv.search.all_products()
    if not products:
        st.info("The catalogue is empty. Add products on the 'Manage Products' page.")
        return
    name = st.selectbox("Select a product", [p.name for p in products])
    product = next(p for p in products if p.name == name)
    show_product_card(product)
    st.divider()
    st.markdown("**Want more information from the web?**")
    if not sv.external.available:
        st.info("Web search is not configured. Add TAVILY_API_KEY to your .env file to enable it.")
    elif st.button("Search the web for this product"):
        with st.spinner("Searching the web..."):
            show_external(sv.external.search(f"{product.brand} {product.name}"))


def page_web(sv: Services) -> None:
    st.subheader("Web Product Search (products outside the catalogue)")
    st.info("This uses the Tavily search API. It searches the public web; it does **not** cover every product "
            "in the world. Prices are shown only when found on a trusted retailer or manufacturer site; "
            "everything else is marked as not verified.")
    if not sv.external.available:
        st.warning("Web search is not configured. Copy `.env.example` to `.env`, add your TAVILY_API_KEY, "
                   "and restart the app.")
    with st.form("web_form"):
        query = st.text_input("Product name and brand", placeholder="e.g. Samsung Galaxy S24 Ultra")
        go = st.form_submit_button("Search the web")
    if go:
        with st.spinner("Searching the web..."):
            show_external(sv.external.search(query))


def page_manage(sv: Services) -> None:
    st.subheader("Manage Products (SQLite database)")
    tab_add, tab_edit, tab_import = st.tabs(["Add product", "Edit / delete", "Import / export"])
    categories = sv.db.get_categories()

    with tab_add:
        with st.form("add_form", clear_on_submit=True):
            name = st.text_input("Name *")
            c1, c2, c3 = st.columns(3)
            brand = c1.text_input("Brand *")
            category = c2.text_input("Category *", placeholder="e.g. " + (categories[0] if categories else "Smartphones"))
            price = c3.number_input(f"Price ({CUR}) *", min_value=0.0, step=500.0)
            warranty = st.number_input("Warranty (months)", min_value=0, value=12)
            specs = st.text_area("Specifications (Key: Value; Key: Value)", placeholder="RAM: 8GB; Storage: 128GB")
            feats = st.text_input("Features (separated by ;)", placeholder="5G; Fast charging")
            desc = st.text_area("Description")
            if st.form_submit_button("Add product"):
                if not (name.strip() and brand.strip() and category.strip()):
                    st.error("Name, brand and category are required.")
                elif sv.db.get_product_by_name(name):
                    st.error("A product with this name already exists.")
                else:
                    sv.db.add_product(Product(
                        name=name, brand=brand, category=category, price=price,
                        specifications=parse_specs(specs), features=parse_semicolon_list(feats),
                        warranty_months=warranty, description=desc,
                        data_source="USER-ADDED (not verified)"))
                    reindex(sv)
                    st.success(f"Added '{name}'. The search index was refreshed.")

    with tab_edit:
        products = sv.db.get_all_products()
        if not products:
            st.info("No products yet.")
        else:
            choice = st.selectbox("Select a product", [p.name for p in products], key="edit_choice")
            p = next(x for x in products if x.name == choice)
            with st.form(f"edit_form_{p.db_id}"):
                name = st.text_input("Name", p.name)
                c1, c2, c3 = st.columns(3)
                brand = c1.text_input("Brand", p.brand)
                category = c2.text_input("Category", p.category)
                price = c3.number_input(f"Price ({CUR})", min_value=0.0, value=float(p.price), step=500.0)
                warranty = st.number_input("Warranty (months)", min_value=0, value=int(p.warranty_months))
                specs = st.text_area("Specifications", specs_to_text(p.specifications))
                feats = st.text_input("Features", "; ".join(p.features))
                desc = st.text_area("Description", p.description)
                if st.form_submit_button("Save changes"):
                    try:
                        sv.db.update_product(p.db_id, Product(
                            name=name, brand=brand, category=category, price=price,
                            specifications=parse_specs(specs), features=parse_semicolon_list(feats),
                            warranty_months=warranty, description=desc, product_id=p.product_id,
                            data_source=p.data_source))
                        reindex(sv)
                        st.success("Saved. The search index was refreshed.")
                    except ValueError as exc:
                        st.error(str(exc))
            st.markdown("---")
            confirm = st.checkbox(f"Yes, permanently delete '{p.name}'")
            if st.button("Delete product"):
                if not confirm:
                    st.error("Tick the confirmation box first.")
                else:
                    sv.db.delete_product(p.db_id)
                    reindex(sv)
                    st.success("Deleted.")
                    st.rerun()

    with tab_import:
        st.markdown(f"The catalogue currently has **{sv.db.count()}** products.")
        upload = st.file_uploader("Import products from a CSV file", type="csv")
        if upload is not None and st.button("Import uploaded CSV"):
            try:
                added = sv.db.import_csv(upload)
                reindex(sv)
                st.success(f"Imported {added} new product(s) (existing names were skipped).")
            except Exception as exc:
                st.error(f"Could not read this CSV: {exc}")
        if st.button("Re-import the bundled sample CSV"):
            added = sv.db.import_csv(SETTINGS.csv_path)
            reindex(sv)
            st.success(f"Added {added} missing sample product(s).")
        all_products = sv.db.get_all_products()
        if all_products:
            frame = pd.DataFrame([p.to_dict() for p in all_products]).drop(columns=["id"])
            st.download_button("Export catalogue as CSV", frame.to_csv(index=False),
                               file_name="catalogue_export.csv", mime="text/csv")


def page_about(sv: Services) -> None:
    st.subheader("About and System Status")
    st.markdown(
        "**Pipeline:** question → intent detection → SQLite search + RAG retrieval (ChromaDB) "
        "→ optional web search (Tavily) → LLM (Gemini) writes an answer using only that context."
    )
    st.markdown("**Status**")
    st.write(f"- Products in database: **{sv.db.count()}**")
    st.write(f"- Vector index entries: **{sv.index_size}**")
    st.write(f"- Embedding backend: **{sv.embedder.backend_name}**")
    st.write(f"- AI model: **{'Gemini (' + SETTINGS.gemini_model + ')' if sv.llm else 'not configured - rule-based answers only'}**")
    st.write(f"- Web search: **{'Tavily configured' if sv.external.available else 'not configured'}**")
    st.markdown("**Limitations**")
    st.markdown(
        "- Local prices are sample data.\n"
        "- Web search covers what Tavily can find; it cannot see every product and may return incomplete specs.\n"
        "- Free API tiers have rate limits; the app shows a message when they are reached."
    )


# ---------------------------------------------------------------------------- main
def main() -> None:
    sv = load_services()
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex
        st.session_state.messages = []
        st.session_state.bot = new_bot(sv)

    st.markdown(
        '<div class="hero"><h1>🛍️ AI-Powered Smart Retail Product Assistant</h1>'
        "<p>Search, compare and get recommendations for electronics, powered by RAG, SQLite and an LLM.</p></div>",
        unsafe_allow_html=True,
    )

    pages = {
        "💬 AI Chatbot": page_chatbot,
        "🔎 Product Search": page_search,
        "⚖️ Compare Products": page_compare,
        "⭐ Recommendations": page_recommend,
        "📄 Product Details": page_details,
        "🌐 Web Product Search": page_web,
        "🛠️ Manage Products": page_manage,
        "ℹ️ About / Status": page_about,
    }
    with st.sidebar:
        st.title("Navigation")
        choice = st.radio("Go to", list(pages.keys()), label_visibility="collapsed")
        st.divider()
        st.caption(f"Products: {sv.db.count()}  |  Index: {sv.index_size}")
        st.caption("AI: " + ("Gemini ✅" if sv.llm else "not configured ⚠️"))
        st.caption("Web search: " + ("Tavily ✅" if sv.external.available else "not configured ⚠️"))
        if sv.embedder.warning:
            st.warning(sv.embedder.warning)
        if not sv.llm:
            st.info("Add GEMINI_API_KEY to .env for AI-written answers. Search, compare and recommend still work.")

    try:
        pages[choice](sv)
    except Exception as exc:
        st.error(f"Something went wrong on this page: {type(exc).__name__}: {exc}")


main()
