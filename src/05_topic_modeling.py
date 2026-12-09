
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data" / "processed"
POWERBI = ROOT / "data" / "powerbi"
METRICS = ROOT / "reports" / "metrics"
FIGURES = ROOT / "reports" / "figures"
MODELS = ROOT / "models"

SEED = 42

print("=" * 70)
print("TRENDPREDICT - TOPIC MODELING AND TRENDS")
print("=" * 70)

# 1. Chargement du corpus

df = pd.read_csv(PROCESSED / "reviews_nlp.csv")

df["filtered_text"] = (
    df["filtered_text"].fillna("").astype(str)
)

print("Corpus size:", len(df))

# 2. Separation pour evaluation LDA

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=SEED
)

train_idx, val_idx = next(
    splitter.split(df, groups=df["order_id"])
)

# 3. Representation Bag of Words

def create_vectorizer():
    return CountVectorizer(
        max_features=6000,
        min_df=5,
        max_df=0.90,
        ngram_range=(1, 1)
    )

vectorizer = create_vectorizer()

X_train = vectorizer.fit_transform(
    df.iloc[train_idx]["filtered_text"]
)

X_val = vectorizer.transform(
    df.iloc[val_idx]["filtered_text"]
)

print("BoW train shape:", X_train.shape)

# 4. Comparaison de plusieurs nombres de topics

results = []
best_perplexity = float("inf")
best_k = None

def create_lda(k):
    return LatentDirichletAllocation(
        n_components=k,
        learning_method="online",
        max_iter=10,
        batch_size=512,
        random_state=SEED,
        n_jobs=2
    )

print("\nLDA BENCHMARK")

for k in [5, 8, 10]:

    start = perf_counter()

    lda = create_lda(k)
    lda.fit(X_train)

    perplexity = lda.perplexity(X_val)

    duration = perf_counter() - start

    results.append({
        "n_topics": k,
        "validation_perplexity": perplexity,
        "training_seconds": duration
    })

    print(
        f"Topics={k} | "
        f"Perplexity={perplexity:.2f} | "
        f"Time={duration:.2f}s",
        flush=True
    )

    if perplexity < best_perplexity:
        best_perplexity = perplexity
        best_k = k

benchmark = pd.DataFrame(results)

benchmark.to_csv(
    POWERBI / "ml_lda_benchmark.csv",
    index=False
)

print("\nBEST NUMBER OF TOPICS:", best_k)

# 5. Modele final sur le corpus complet
# Utilisation descriptive, apres selection de K

vectorizer = create_vectorizer()

X = vectorizer.fit_transform(
    df["filtered_text"]
)

lda = create_lda(best_k)

lda.fit(X)

topic_probabilities = lda.transform(X)

df["topic_id"] = topic_probabilities.argmax(axis=1)

df["topic_probability"] = (
    topic_probabilities.max(axis=1)
)

df["lda_empty_vector"] = (
    np.asarray(X.sum(axis=1)).ravel() == 0
)

# Exclure les textes sans terme connu
# des statistiques thematiques

valid = df.loc[~df["lda_empty_vector"]].copy()

print("Reviews assigned:", len(valid))
print("Empty BoW vectors:", df["lda_empty_vector"].sum())

# 6. Extraction des mots dominants

terms = vectorizer.get_feature_names_out()

topic_terms = []
topic_summary = []

print("\nTOPIC INTERPRETATION")

for topic_id, weights in enumerate(lda.components_):

    top_indices = weights.argsort()[-15:][::-1]

    keywords = [terms[i] for i in top_indices]

    subset = valid[
        valid["topic_id"].eq(topic_id)
    ]

    topic_summary.append({
        "topic_id": topic_id,
        "topic_name": f"Topic {topic_id}",
        "review_count": len(subset),
        "average_rating": subset["review_score"].mean(),
        "negative_rate": subset[
            "sentiment_label"
        ].eq("negative").mean(),
        "positive_rate": subset[
            "sentiment_label"
        ].eq("positive").mean(),
        "keywords": ", ".join(keywords)
    })

    print(f"\nTOPIC {topic_id}")
    print("Keywords:", ", ".join(keywords))
    print("Reviews:", len(subset))
    print("Average rating:", round(
        subset["review_score"].mean(), 2
    ))

    for rank, idx in enumerate(top_indices, 1):

        topic_terms.append({
            "topic_id": topic_id,
            "rank": rank,
            "term": terms[idx],
            "weight": float(weights[idx] / weights.sum())
        })

    examples = subset.nlargest(
        3, "topic_probability"
    )

    for _, row in examples.iterrows():
        print("Example:", row["original_text"])

# 7. Export des connaissances LDA

pd.DataFrame(topic_summary).to_csv(
    POWERBI / "ml_topic_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(topic_terms).to_csv(
    POWERBI / "ml_topic_terms.csv",
    index=False,
    encoding="utf-8-sig"
)

valid[[
    "review_key",
    "order_id",
    "topic_id",
    "topic_probability"
]].to_csv(
    POWERBI / "ml_review_topics.csv",
    index=False
)

# 8. Analyse temporelle des thematiques

valid["review_date"] = pd.to_datetime(
    valid["review_creation_date"],
    errors="coerce"
)

dated = valid.dropna(
    subset=["review_date"]
).copy()

dated["month"] = (
    dated["review_date"].dt.to_period("M")
)

months = pd.period_range(
    dated["month"].min(),
    dated["month"].max(),
    freq="M"
)

index = pd.MultiIndex.from_product(
    [months, range(best_k)],
    names=["month", "topic_id"]
)

monthly = (
    dated.groupby(["month", "topic_id"])
    .agg(
        review_count=("review_key", "size"),
        average_rating=("review_score", "mean"),
        negative_count=(
            "sentiment_label",
            lambda s: s.eq("negative").sum()
        )
    )
    .reindex(index)
    .reset_index()
)

for col in ["review_count", "negative_count"]:
    monthly[col] = monthly[col].fillna(0).astype(int)

monthly["total_month_reviews"] = (
    monthly.groupby("month")["review_count"]
    .transform("sum")
)

monthly["topic_share"] = (
    monthly["review_count"]
    / monthly["total_month_reviews"].replace(0, np.nan)
)

monthly["negative_rate"] = (
    monthly["negative_count"]
    / monthly["review_count"].replace(0, np.nan)
)

monthly = monthly.sort_values(
    ["topic_id", "month"]
)

monthly["previous_share"] = (
    monthly.groupby("topic_id")["topic_share"]
    .shift(1)
)

monthly["previous_month_reviews"] = (
    monthly.groupby("topic_id")["total_month_reviews"]
    .shift(1)
)

monthly["previous_topic_count"] = (
    monthly.groupby("topic_id")["review_count"]
    .shift(1)
)

# Variation en points de pourcentage

monthly["share_change_pp"] = (
    monthly["topic_share"]
    - monthly["previous_share"]
) * 100

# 9. Detection exploratoire des tendances
# Exclusion des mois limites et des faibles volumes

eligible = (
    monthly["month"].gt(months.min() + 1)
    & monthly["month"].lt(months.max())
    & monthly["total_month_reviews"].ge(100)
    & monthly["previous_month_reviews"].ge(100)
    & monthly["review_count"].ge(20)
    & monthly["previous_topic_count"].ge(20)
)

monthly["trend_status"] = "Insufficient data"

monthly.loc[eligible, "trend_status"] = "Stable"

monthly.loc[
    eligible & monthly["share_change_pp"].ge(2),
    "trend_status"
] = "Rising"

monthly.loc[
    eligible & monthly["share_change_pp"].le(-2),
    "trend_status"
] = "Declining"

monthly["month"] = monthly["month"].astype(str)

monthly.to_csv(
    POWERBI / "ml_topic_monthly_trends.csv",
    index=False
)

print("\nSTRONGEST RISING TRENDS")

rising = monthly[
    monthly["trend_status"].eq("Rising")
].nlargest(15, "share_change_pp")

print(rising[[
    "month",
    "topic_id",
    "review_count",
    "topic_share",
    "share_change_pp",
    "negative_rate"
]].to_string(index=False))

# 10. Visualisation temporelle

plot_df = monthly[
    monthly["total_month_reviews"].ge(100)
].copy()

plot_df["month_date"] = pd.to_datetime(
    plot_df["month"] + "-01"
)

plot_df["topic_share_pct"] = (
    plot_df["topic_share"] * 100
)

plt.figure(figsize=(13, 7))

sns.lineplot(
    data=plot_df,
    x="month_date",
    y="topic_share_pct",
    hue="topic_id",
    palette="tab10",
    marker="o"
)

plt.title("TrendPredict - Topic Evolution")
plt.xlabel("Month")
plt.ylabel("Share of text reviews (%)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    FIGURES / "08_topic_evolution.png",
    dpi=160
)

plt.close()

# 11. Comparaison de perplexite

plt.figure(figsize=(8, 5))

plt.plot(
    benchmark["n_topics"],
    benchmark["validation_perplexity"],
    marker="o"
)

plt.xlabel("Number of topics")
plt.ylabel("Validation perplexity")
plt.title("LDA - Topic Selection")
plt.tight_layout()

plt.savefig(
    FIGURES / "09_lda_perplexity.png",
    dpi=160
)

plt.close()

# 12. Heatmap des tendances

heatmap = plot_df.pivot(
    index="topic_id",
    columns="month",
    values="topic_share_pct"
)

plt.figure(figsize=(15, 6))

sns.heatmap(
    heatmap,
    cmap="YlGnBu",
    annot=False
)

plt.title("Monthly Topic Share")
plt.xlabel("Month")
plt.ylabel("Topic")
plt.tight_layout()

plt.savefig(
    FIGURES / "10_topic_heatmap.png",
    dpi=160
)

plt.close()

# 13. Noms interpretatifs des clusters K-means

cluster_names = {
    0: "Commandes non recues",
    1: "Satisfaction generale et avis divers",
    2: "Livraison anticipee",
    3: "Recommandation produit",
    4: "Experience achat et enseigne",
    5: "Qualite et rapport qualite-prix",
    6: "Livraison rapide",
    7: "Produits incorrects ou defectueux",
    8: "Appreciation produit",
    9: "Non-livraison et reclamations"
}

pd.DataFrame([
    {
        "cluster_id": k,
        "cluster_name": v
    }
    for k, v in cluster_names.items()
]).to_csv(
    POWERBI / "dim_cluster.csv",
    index=False,
    encoding="utf-8-sig"
)

# 14. Sauvegarde des modeles

joblib.dump(
    lda,
    MODELS / "lda_model.joblib"
)

joblib.dump(
    vectorizer,
    MODELS / "lda_vectorizer.joblib"
)

summary = {
    "corpus_size": len(df),
    "assigned_reviews": len(valid),
    "best_n_topics": best_k,
    "validation_perplexity": float(best_perplexity),
    "vocabulary_size": X.shape[1],
    "rising_topic_months": int(
        monthly["trend_status"].eq("Rising").sum()
    ),
    "declining_topic_months": int(
        monthly["trend_status"].eq("Declining").sum()
    ),
    "trend_threshold_pp": 2,
    "minimum_month_reviews": 100,
    "minimum_topic_reviews": 20
}

with open(
    METRICS / "topic_modeling_summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

print("\nTOPIC MODELING SUMMARY")

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nTOPIC MODELING COMPLETED")
