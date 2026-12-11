"""Headless UI tests: Streamlit's AppTest runs app.py and lets us click real buttons and fill real forms."""
import dataclasses
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import utils.config as config

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGE_CHAT, PAGE_SEARCH, PAGE_COMPARE = "💬 AI Chatbot", "🔎 Product Search", "⚖️ Compare Products"
PAGE_RECOMMEND, PAGE_DETAILS, PAGE_WEB = "⭐ Recommendations", "📄 Product Details", "🌐 Web Product Search"
PAGE_MANAGE, PAGE_ABOUT = "🛠️ Manage Products", "ℹ️ About / Status"


@pytest.fixture()
def app(tmp_path, monkeypatch):
    """A fresh app with a temp database, no API keys and the offline embedder."""
    base = config.Settings()
    settings = dataclasses.replace(
        base, db_path=tmp_path / "ui.db", chroma_dir=tmp_path / "chroma",
        gemini_api_key="", tavily_api_key="")
    monkeypatch.setattr(config, "get_settings", lambda: settings)

    import services.embedding_service as es

    class Offline:
        def __init__(self, *a, **k):
            raise OSError("offline test")

    monkeypatch.setattr(es, "SentenceTransformerEmbedder", Offline)
    st.cache_resource.clear()
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    yield at
    st.cache_resource.clear()


def go(at, page):
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_every_page_loads(app):
    for page in app.sidebar.radio[0].options:
        go(app, page)
        assert not app.error, f"{page}: {[e.value for e in app.error]}"


def test_chat_answers_and_remembers(app):
    app.chat_input[0].set_value("Show Samsung phones under 20000").run()
    assert not app.exception
    texts = [m.markdown[0].value for m in app.chat_message if m.markdown]
    assert any("Samsung" in t for t in texts)
    app.chat_input[0].set_value("which one is cheaper?").run()
    assert not app.exception
    assert len(app.chat_message) == 4


def test_clear_chat_button_removes_messages(app):
    app.chat_input[0].set_value("cheapest laptop").run()
    assert len(app.chat_message) == 2
    button(app, "Clear chat").click().run()
    assert len(app.chat_message) == 0


def test_new_conversation_button(app):
    app.chat_input[0].set_value("cheapest laptop").run()
    old_session = app.session_state.session_id
    button(app, "New conversation").click().run()
    assert app.session_state.session_id != old_session and len(app.chat_message) == 0


def test_example_buttons_work(app):
    button(app, "Show Samsung phones under 20000").click().run()
    assert not app.exception and len(app.chat_message) == 2


def test_chat_unknown_product_message(app):
    app.chat_input[0].set_value("blorp zzz quantum").run()
    assert any("could not find" in m.markdown[0].value for m in app.chat_message if m.markdown)


def test_search_page_filters(app):
    go(app, PAGE_SEARCH)
    app.text_input[0].set_value("amoled").run()
    button(app, "Search").click().run()
    assert not app.exception
    assert any("product(s) found" in m.value for m in app.markdown)


def test_compare_needs_two_products(app):
    go(app, PAGE_COMPARE)
    app.multiselect[0].set_value(["OnePlus Titan 12R"]).run()
    button(app, "Compare selected products").click().run()
    assert any("at least two" in e.value for e in app.error)


def test_compare_two_products(app):
    go(app, PAGE_COMPARE)
    app.multiselect[0].set_value(["Asus TUF Gaming F15", "Asus VivoBook Go 14"]).run()
    app.text_input[0].set_value("gaming").run()
    button(app, "Compare selected products").click().run()
    assert not app.exception and not app.error
    assert any("Asus TUF Gaming F15 matches" in s.value for s in app.success)


def test_recommendation_page(app):
    go(app, PAGE_RECOMMEND)
    button(app, "Recommend").click().run()
    assert not app.exception
    assert any("match score" in m.value for m in app.markdown)


def test_recommendation_no_results_warning(app):
    go(app, PAGE_RECOMMEND)
    app.number_input[1].set_value(100)             # maximum budget = 100 (inside a form, applied on submit)
    button(app, "Recommend").click().run()
    assert any("No products" in w.value for w in app.warning)


def test_details_page_and_web_not_configured(app):
    go(app, PAGE_DETAILS)
    assert any("not configured" in i.value for i in app.info)
    go(app, PAGE_WEB)
    assert any("not configured" in w.value for w in app.warning)


def test_web_search_page_without_key_shows_friendly_error(app):
    go(app, PAGE_WEB)
    app.text_input[0].set_value("iPhone 16").run()
    button(app, "Search the web").click().run()
    assert any("TAVILY_API_KEY" in w.value for w in app.warning)


def test_add_product_validation_and_success(app):
    go(app, PAGE_MANAGE)
    button(app, "Add product").click().run()
    assert any("required" in e.value for e in app.error)
    app.text_input[0].set_value("Zephyr Quantum X1")      # Name
    app.text_input[1].set_value("Zephyr")                 # Brand
    app.text_input[2].set_value("Smartphones")            # Category
    button(app, "Add product").click().run()
    assert any("Added 'Zephyr Quantum X1'" in s.value for s in app.success)
    # now searchable from the chatbot without any code change
    go(app, PAGE_CHAT)
    app.chat_input[0].set_value("tell me about Zephyr Quantum X1").run()
    assert any("Zephyr Quantum X1" in m.markdown[0].value for m in app.chat_message if m.markdown)


def test_delete_requires_confirmation(app):
    go(app, PAGE_MANAGE)
    button(app, "Delete product").click().run()
    assert any("confirmation" in e.value for e in app.error)


def test_about_page_reports_status(app):
    go(app, PAGE_ABOUT)
    text = " ".join(m.value for m in app.markdown)
    assert "Products in database" in text and "Embedding backend" in text
