
from pathlib import Path
from time import perf_counter
import json

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data" / "processed"
POWERBI = ROOT / "data" / "powerbi"
METRICS = ROOT / "reports" / "metrics"
FIGURES = ROOT / "reports" / "figures"

SEED = 42

print("=" * 70)
print("TRENDPREDICT - CLUSTERING")
print("=" * 70)

# 1. Chargement des avis

df = pd.read_csv(
    PROCESSED / "reviews_nlp.csv"
)

df["filtered_text"] = (
    df["filtered_text"].fillna("").astype(str)
)

print("Corpus size:", len(df))

# 2. Representation TF-IDF

vectorizer = TfidfVectorizer(
    max_features=12000,
    min_df=5,
    max_df=0.90,
    ngram_range=(1, 2),
    sublinear_tf=True
)

X = vectorizer.fit_transform(
    df["filtered_text"]
)

print("TF-IDF shape:", X.shape)

# 3. Reduction de dimension avec SVD

svd = TruncatedSVD(
    n_components=50,
    n_iter=5,
    random_state=SEED
)

X_reduced = svd.fit_transform(X)
X_reduced = normalize(X_reduced)

explained_variance = float(
    svd.explained_variance_ratio_.sum()
)

print("SVD shape:", X_reduced.shape)
print("Explained variance:", explained_variance)

# 4. Echantillon fixe pour evaluation rapide

rng = np.random.default_rng(SEED)

sample_idx = rng.choice(
    len(df),
    size=min(2500, len(df)),
    replace=False
)

X_sample = X_reduced[sample_idx]

# 5. Recherche du meilleur nombre de clusters

results = []
best_score = -1
best_k = None
best_model = None

print("\nK-MEANS BENCHMARK")

for k in [3, 4, 5, 6, 8, 10]:

    start = perf_counter()

    model = KMeans(
        n_clusters=k,
        n_init=5,
        max_iter=150,
        random_state=SEED
    )

    model.fit(X_reduced)

    sample_labels = model.predict(X_sample)

    score = silhouette_score(
        X_sample,
        sample_labels
    )

    duration = perf_counter() - start

    results.append({
        "algorithm": "KMeans",
        "n_clusters": k,
        "silhouette": score,
        "inertia": model.inertia_,
        "training_seconds": duration,
        "evaluation_scope": "fixed_sample"
    })

    print(
        f"K={k:2d} | "
        f"Silhouette={score:.4f} | "
        f"Inertia={model.inertia_:.2f} | "
        f"Time={duration:.2f}s",
        flush=True
    )

    if score > best_score:
        best_score = score
        best_k = k
        best_model = model

print("\nBEST K:", best_k)
print("BEST SILHOUETTE:", best_score)

# 6. Classification ascendante hierarchique
# Comparaison sur le meme echantillon

print("\nHIERARCHICAL CLUSTERING")

start = perf_counter()

cah = AgglomerativeClustering(
    n_clusters=best_k,
    linkage="ward"
)

cah_labels = cah.fit_predict(X_sample)

cah_score = silhouette_score(
    X_sample,
    cah_labels
)

results.append({
    "algorithm": "CAH_Ward",
    "n_clusters": best_k,
    "silhouette": cah_score,
    "inertia": None,
    "training_seconds": perf_counter() - start,
    "evaluation_scope": "fixed_sample"
})

print("CAH silhouette:", cah_score)

benchmark = pd.DataFrame(results)

benchmark.to_csv(
    POWERBI / "ml_clustering_benchmark.csv",
    index=False
)

# 7. Attribution des clusters K-means

df["cluster_id"] = best_model.labels_

# 8. Extraction des termes dominants

terms = vectorizer.get_feature_names_out()

cluster_terms = []
cluster_summary = []

print("\nCLUSTER INTERPRETATION")

for cluster in range(best_k):

    mask = df["cluster_id"].eq(cluster).to_numpy()

    mean_tfidf = np.asarray(
        X[mask].mean(axis=0)
    ).ravel()

    top_indices = mean_tfidf.argsort()[-12:][::-1]

    keywords = [terms[i] for i in top_indices]

    subset = df.loc[mask]

    cluster_summary.append({
        "cluster_id": cluster,
        "review_count": len(subset),
        "average_rating": subset["review_score"].mean(),
        "negative_rate": (
            subset["sentiment_label"]
            .eq("negative").mean()
        ),
        "positive_rate": (
            subset["sentiment_label"]
            .eq("positive").mean()
        ),
        "keywords": ", ".join(keywords)
    })

    for rank, idx in enumerate(top_indices, 1):
        cluster_terms.append({
            "cluster_id": cluster,
            "rank": rank,
            "term": terms[idx],
            "mean_tfidf": float(mean_tfidf[idx])
        })

    print(f"\nCluster {cluster}")
    print("Reviews:", len(subset))
    print("Average rating:", round(
        subset["review_score"].mean(), 2
    ))
    print("Keywords:", ", ".join(keywords))

    # Exemples proches du centre du cluster

    indices = np.flatnonzero(mask)

    distances = np.linalg.norm(
        X_reduced[indices]
        - best_model.cluster_centers_[cluster],
        axis=1
    )

    closest = indices[np.argsort(distances)[:3]]

    for idx in closest:
        print(
            "Example:",
            df.iloc[idx]["original_text"]
        )

# 9. Export Power BI

pd.DataFrame(cluster_summary).to_csv(
    POWERBI / "ml_cluster_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(cluster_terms).to_csv(
    POWERBI / "ml_cluster_terms.csv",
    index=False,
    encoding="utf-8-sig"
)

df[[
    "review_key",
    "order_id",
    "cluster_id"
]].to_csv(
    POWERBI / "ml_review_clusters.csv",
    index=False
)

# 10. Projection PCA en 2 dimensions

pca = PCA(
    n_components=2,
    random_state=SEED
)

coords = pca.fit_transform(X_reduced)

projection = pd.DataFrame({
    "review_key": df["review_key"],
    "cluster_id": df["cluster_id"],
    "pca_x": coords[:, 0],
    "pca_y": coords[:, 1]
})

projection.to_csv(
    POWERBI / "ml_cluster_projection.csv",
    index=False
)

# 11. Visualisation des clusters

plot_df = projection.sample(
    n=min(5000, len(projection)),
    random_state=SEED
)

plt.figure(figsize=(10, 7))

sns.scatterplot(
    data=plot_df,
    x="pca_x",
    y="pca_y",
    hue="cluster_id",
    palette="tab10",
    alpha=0.5,
    s=20
)

plt.title("TrendPredict - Review Clusters")
plt.tight_layout()

plt.savefig(
    FIGURES / "05_review_clusters.png",
    dpi=160
)

plt.close()

# 12. Courbe de silhouette

kmeans_results = benchmark[
    benchmark["algorithm"].eq("KMeans")
]

plt.figure(figsize=(8, 5))

plt.plot(
    kmeans_results["n_clusters"],
    kmeans_results["silhouette"],
    marker="o"
)

plt.xlabel("Number of clusters")
plt.ylabel("Silhouette score")
plt.title("K-means - Silhouette Analysis")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES / "06_silhouette_analysis.png",
    dpi=160
)

plt.close()

# 13. Methode du coude

plt.figure(figsize=(8, 5))

plt.plot(
    kmeans_results["n_clusters"],
    kmeans_results["inertia"],
    marker="o"
)

plt.xlabel("Number of clusters")
plt.ylabel("Inertia")
plt.title("K-means - Elbow Method")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURES / "07_elbow_method.png",
    dpi=160
)

plt.close()

# 14. Resume des experiences

summary = {
    "corpus_size": len(df),
    "tfidf_features": X.shape[1],
    "svd_components": 50,
    "svd_explained_variance": explained_variance,
    "best_k": best_k,
    "kmeans_silhouette": float(best_score),
    "cah_silhouette": float(cah_score),
    "evaluation_sample_size": len(sample_idx)
}

with open(
    METRICS / "clustering_summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

print("\nCLUSTERING SUMMARY")

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nCLUSTERING COMPLETED")
