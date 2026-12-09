
from pathlib import Path
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[1]
POWERBI = ROOT / "data" / "powerbi"
METRICS = ROOT / "reports" / "metrics"

print("=" * 70)
print("TRENDPREDICT - WEB MINING FINAL VALIDATION")
print("=" * 70)

# 1. Noms interpretatifs des topics

topic_names = {
    0: "Problemes de livraison et reclamations",
    1: "Respect des delais et livraison anticipee",
    2: "Produits non conformes et commandes incompletes",
    3: "Qualite des produits et satisfaction",
    4: "Experience achat et marketplace"
}

topics = pd.read_csv(
    POWERBI / "ml_topic_summary.csv"
)

assert set(topics["topic_id"]) == set(topic_names)

topics["topic_name"] = (
    topics["topic_id"].map(topic_names)
)

topics.to_csv(
    POWERBI / "ml_topic_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

topics[[
    "topic_id",
    "topic_name"
]].to_csv(
    POWERBI / "dim_topic.csv",
    index=False,
    encoding="utf-8-sig"
)

# 2. Chargement des resultats Web Mining

reviews = pd.read_csv(
    POWERBI / "fact_reviews.csv"
)

clusters = pd.read_csv(
    POWERBI / "ml_review_clusters.csv"
)

lda = pd.read_csv(
    POWERBI / "ml_review_topics.csv"
)

predictions = pd.read_csv(
    POWERBI / "ml_test_predictions.csv"
)

# 3. Verification des identifiants

for name, df in [
    ("Reviews", reviews),
    ("Clusters", clusters),
    ("Topics", lda),
    ("Test predictions", predictions)
]:
    assert df["review_key"].is_unique
    print(f"{name}: unique review_key - PASS")

review_keys = set(reviews["review_key"])

for name, df in [
    ("Clusters", clusters),
    ("Topics", lda),
    ("Predictions", predictions)
]:
    assert set(df["review_key"]).issubset(review_keys)
    print(f"{name}: referential integrity - PASS")

# 4. Verification de la correspondance des commandes

for name, df in [
    ("Clusters", clusters),
    ("Topics", lda),
    ("Predictions", predictions)
]:
    check = df[[
        "review_key", "order_id"
    ]].merge(
        reviews[["review_key", "order_id"]],
        on="review_key",
        suffixes=("_ml", "_source"),
        validate="one_to_one"
    )

    assert check["order_id_ml"].eq(
        check["order_id_source"]
    ).all()

    print(f"{name}: order mapping - PASS")

# 5. Consolidation des connaissances

knowledge = clusters.merge(
    lda.drop(columns=["order_id"]),
    on="review_key",
    how="left",
    validate="one_to_one"
)

knowledge = knowledge.merge(
    predictions[[
        "review_key",
        "predicted_sentiment",
        "correct_prediction"
    ]],
    on="review_key",
    how="left",
    validate="one_to_one"
)

knowledge["is_test_review"] = (
    knowledge["predicted_sentiment"].notna()
)

knowledge["topic_available"] = (
    knowledge["topic_id"].notna()
)

knowledge["topic_id"] = (
    knowledge["topic_id"].astype("Int64")
)

knowledge["correct_prediction"] = (
    knowledge["correct_prediction"].astype("Int64")
)

assert len(knowledge) == len(clusters)
assert knowledge["review_key"].is_unique

knowledge.to_csv(
    POWERBI / "fact_web_mining.csv",
    index=False,
    encoding="utf-8-sig"
)

# 6. Verification des tendances

trends = pd.read_csv(
    POWERBI / "ml_topic_monthly_trends.csv"
)

assert not trends.duplicated(
    ["month", "topic_id"]
).any()

monthly_shares = (
    trends.groupby("month")["topic_share"]
    .sum(min_count=1)
    .dropna()
)

assert (
    monthly_shares.sub(1).abs() < 0.000001
).all()

print("Monthly topic shares: PASS")

# 7. Rapport final de validation

summary = {
    "total_reviews": len(reviews),
    "web_mining_reviews": len(knowledge),
    "reviews_with_cluster": int(
        knowledge["cluster_id"].notna().sum()
    ),
    "reviews_with_topic": int(
        knowledge["topic_available"].sum()
    ),
    "test_predictions": int(
        knowledge["is_test_review"].sum()
    ),
    "duplicate_review_keys": int(
        knowledge["review_key"].duplicated().sum()
    ),
    "validation_status": "PASS"
}

with open(
    METRICS / "web_mining_validation.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

print("\nFINAL WEB MINING SUMMARY")

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nWEB MINING VALIDATION COMPLETED")
