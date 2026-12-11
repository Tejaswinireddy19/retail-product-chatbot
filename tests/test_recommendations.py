from models.product import Product
from services.recommendation_engine import (BrandStrategy, RecommendationEngine, ScoringStrategy,
                                            UserPreferences)


def test_respects_budget(recommender):
    recs = recommender.recommend(UserPreferences(category="Laptops", budget_max=50000), top_n=10)
    assert recs and all(r.product.price <= 50000 for r in recs)


def test_respects_min_budget_and_category(recommender):
    recs = recommender.recommend(UserPreferences(category="Smartphones", budget_min=30000, budget_max=60000), top_n=10)
    assert recs and all(30000 <= r.product.price <= 60000 and r.product.category == "Smartphones" for r in recs)


def test_requirement_based(recommender):
    recs = recommender.recommend(UserPreferences(category="Laptops", budget_max=100000, requirements="gaming"), top_n=3)
    assert recs and all("gaming" in r.product.name.lower() or "rtx" in str(r.product.specifications).lower()
                        or "gaming" in " ".join(r.product.features).lower() for r in recs)


def test_feature_based_noise_cancellation(recommender):
    recs = recommender.recommend(UserPreferences(category="Headphones", requirements="noise cancellation"), top_n=5)
    assert recs
    for r in recs:
        assert r.product.specifications.get("Noise Cancellation", "None") != "None" or "anc" in r.product.name.lower()


def test_brand_preference_boosts_ranking(recommender):
    base = recommender.recommend(UserPreferences(category="Headphones"), top_n=30)
    brand = base[-1].product.brand           # a brand that normally ranks last
    boosted = recommender.recommend(UserPreferences(category="Headphones", brands=[brand]), top_n=30)
    pos = lambda recs: next(i for i, r in enumerate(recs) if r.product.brand == brand)
    assert pos(base) > 0
    assert pos(boosted) < pos(base)
    assert boosted[0].product.brand == brand
    assert "preferred brand" in boosted[0].explanation


def test_every_recommendation_has_an_explanation(recommender):
    recs = recommender.recommend(UserPreferences(category="Tablets", budget_max=40000, requirements="stylus"), top_n=3)
    assert recs and all(r.explanation.strip() for r in recs)
    assert any("budget" in r.explanation for r in recs)


def test_results_sorted_by_score(recommender):
    recs = recommender.recommend(UserPreferences(category="Smartphones", budget_max=40000, requirements="camera"), top_n=10)
    scores = [r.score for r in recs]
    assert scores == sorted(scores, reverse=True)


def test_impossible_budget_returns_empty_and_message(recommender):
    prefs = UserPreferences(category="Smartphones", budget_max=500)
    assert recommender.recommend(prefs) == []
    assert "No products" in recommender.no_result_message(prefs)


def test_top_n_limit(recommender):
    assert len(recommender.recommend(UserPreferences(category="Laptops"), top_n=2)) == 2


def test_custom_strategy_polymorphism(db):
    class CheapestFirst(ScoringStrategy):
        weight = 1.0
        def applies(self, prefs): return True
        def score(self, product, prefs, currency): return 1 - min(product.price / 200000, 1), "cheap"

    engine = RecommendationEngine(db, strategies=[CheapestFirst()])
    recs = engine.recommend(UserPreferences(category="Laptops"), top_n=3)
    assert recs[0].product.price == min(p.price for p in db.search_products(category="Laptops"))
