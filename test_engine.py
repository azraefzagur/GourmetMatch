from src.recommender import GourmetRecommender

engine = GourmetRecommender()

print("Recommendation engine loaded!")

users = engine.get_users()

print("Available users:", len(users))

user_id = "AF2BLE54TEMGZ546U763ZHZRXC4A"

for method in ["content", "hybrid", "popularity"]:

    print(f"\nMethod: {method}")

    recommendations = engine.recommend(
        user_id,
        method=method,
        top_k=5
    )

    print(
        recommendations[
            ["title", "recommendation_score"]
        ].to_string(index=False)
    )

    assert len(recommendations) == 5
    assert recommendations["parent_asin"].is_unique

    seen = (
        engine.seen_history.get(user_id, set())
        | set(engine.user_history[user_id])
    )

    assert not (
        set(recommendations["parent_asin"]) & seen
    )

assert engine.recommend("invalid_user").empty

print("\nAll recommendation tests passed!")