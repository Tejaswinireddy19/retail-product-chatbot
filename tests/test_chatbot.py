from tests.fakes import FailingLLM, FakeLLM, FakeTavily
from services.external_search import ExternalProductSearch


def test_search_intent_uses_database_not_hardcoding(make_bot):
    r = make_bot().respond("Show Samsung phones under 20000")
    assert r.intent == "search" and r.products
    assert all(p.brand == "Samsung" and p.price <= 20000 for p in r.products)
    assert "sample" in r.text.lower()


def test_compare_intent(make_bot):
    r = make_bot().respond("compare Galaxy Prime S 256GB and Pixel-class Pro XL 256GB")
    assert r.intent == "compare" and len(r.products) == 2 and "cheapest" in r.text


def test_recommend_intent_explains(make_bot):
    r = make_bot().respond("recommend a gaming laptop under 80000")
    assert r.intent == "recommend" and r.products
    assert all(p.price <= 80000 for p in r.products) and "Matches all your needs" in r.text


def test_cheapest_question(make_bot):
    r = make_bot().respond("what is the cheapest tablet?")
    assert r.products[0].category == "Tablets" and r.products[0].price == min(p.price for p in r.products)


def test_follow_up_uses_previous_products(make_bot):
    bot = make_bot()
    bot.respond("recommend a gaming laptop under 80000")
    r = bot.respond("which one is cheaper?")
    assert r.intent == "follow_up" and "cheapest" in r.text


def test_follow_up_compare_without_names_uses_last_products(make_bot):
    bot = make_bot()
    bot.respond("recommend a gaming laptop under 80000")
    r = bot.respond("compare them")
    assert r.intent == "compare" and len(r.products) >= 2


def test_conversation_history_and_clear(make_bot):
    bot = make_bot()
    bot.respond("Show Samsung phones under 20000")
    assert [m["role"] for m in bot.history] == ["user", "assistant"]
    bot.clear()
    assert bot.history == []
    assert bot.respond("which one is cheaper?").intent != "follow_up"


def test_history_is_sent_to_llm(make_bot):
    llm = FakeLLM()
    bot = make_bot(llm=llm)
    bot.respond("Show Samsung phones under 20000")
    bot.respond("which one is cheaper?")
    assert len(llm.calls[1][1]) == 2  # previous user + assistant turn


def test_llm_prompt_contains_only_catalogue_facts_and_rules(make_bot):
    llm = FakeLLM("done")
    r = make_bot(llm=llm).respond("tell me about OnePlus Titan 12R")
    system, _, prompt = llm.calls[0]
    assert r.text == "done" and r.used_llm
    assert "NEVER invent" in system and "OnePlus Titan 12R" in prompt and "sample" in prompt.lower()


def test_llm_failure_falls_back_to_facts(make_bot):
    r = make_bot(llm=FailingLLM()).respond("Show Samsung phones under 20000")
    assert not r.used_llm and "rate limit" in r.notice and "Samsung" in r.text


def test_no_llm_configured_still_answers(make_bot):
    r = make_bot(llm=None).respond("tell me about OnePlus Titan 12R")
    assert "OnePlus Titan 12R" in r.text and "not configured" in r.notice


def test_unknown_product_is_not_invented(make_bot):
    r = make_bot().respond("blorp zzz quantum")
    assert "could not find" in r.text and not r.products


def test_unknown_product_without_web_search_explains_limit(make_bot):
    r = make_bot(llm=FakeLLM()).respond("blorp zzz quantum")
    assert "won't guess" in r.text and "Web search is not configured" in r.text


def test_missing_information_is_not_fabricated_by_llm(make_bot):
    llm = FakeLLM("should not be called")
    r = make_bot(llm=llm).respond("blorp zzz quantum")
    assert llm.calls == [] and not r.used_llm  # no context -> no LLM call -> no hallucination


def test_web_search_results_are_labelled_external(make_bot, fake_web):
    r = make_bot(external=fake_web).respond("search the web for Samsung Galaxy S24 Ultra")
    assert r.intent == "web" and r.external.ok
    assert "not verified" in r.text and "samsung.com" in r.text and "price not verified" in r.text


def test_web_prompt_marks_external_as_unverified(make_bot, fake_web):
    llm = FakeLLM()
    make_bot(llm=llm, external=fake_web).respond("search the web for Samsung Galaxy S24 Ultra")
    prompt = llm.calls[0][2]
    assert "EXTERNAL WEB RESULTS (unverified" in prompt and "https://www.samsung.com/in/s24" in prompt


def test_external_api_failure_is_handled(make_bot):
    web = ExternalProductSearch(client=FakeTavily(raises=Exception("429 usage limit")))
    r = make_bot(external=web).respond("search the web for Samsung Galaxy S24 Ultra")
    assert "limit" in r.text.lower() and not r.external.ok


def test_policy_question_reads_documents(make_bot):
    r = make_bot().respond("what is your return policy?")
    assert r.intent == "knowledge" and any(c.kind == "document" for c in r.chunks)


def test_empty_message(make_bot):
    assert "Please type" in make_bot().respond("   ").text


def test_message_variants_same_meaning(make_bot):
    bot = make_bot()
    a = {p.name for p in bot.respond("show me phones under 15000").products}
    b = {p.name for p in bot.respond("any smartphones below 15k?").products}
    c = {p.name for p in bot.respond("mobiles costing up to 15000").products}
    assert a and a == b == c
