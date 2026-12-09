from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports" / "metrics"

REPORTS.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("TRENDPREDICT - DATA UNDERSTANDING")
print("=" * 70)

summary = []
quality = []

for file in sorted(RAW.glob("*.csv")):

    df = pd.read_csv(file)

    print(f"\nDATASET : {file.name}")
    print("-" * 70)
    print(f"Lignes : {len(df):,}")
    print(f"Colonnes : {len(df.columns)}")
    print(f"Doublons exacts : {df.duplicated().sum()}")

    print("\nStructure :")
    print(df.dtypes.to_string())

    print("\nValeurs manquantes :")
    print(df.isna().sum().to_string())

    summary.append({
        "dataset": file.name,
        "rows": len(df),
        "columns": len(df.columns),
        "duplicates": df.duplicated().sum(),
        "size_mb": round(file.stat().st_size / 1e6, 2)
    })

    for col in df.columns:
        quality.append({
            "dataset": file.name,
            "column": col,
            "dtype": str(df[col].dtype),
            "missing_count": df[col].isna().sum(),
            "missing_pct": round(
                df[col].isna().mean() * 100, 2
            ),
            "unique_values": df[col].nunique()
        })

summary_df = pd.DataFrame(summary)
quality_df = pd.DataFrame(quality)

summary_df.to_csv(
    REPORTS / "dataset_summary.csv", index=False
)

quality_df.to_csv(
    REPORTS / "data_quality.csv", index=False
)

print("\n" + "=" * 70)
print("GLOBAL SUMMARY")
print("=" * 70)

print(summary_df.to_string(index=False))

# Analyse du dataset principal du Web Mining

reviews = pd.read_csv(
    RAW / "olist_order_reviews_dataset.csv"
)

print("\n" + "=" * 70)
print("WEB MINING - REVIEWS ANALYSIS")
print("=" * 70)

print("Nombre total d'avis :", len(reviews))

print(
    "Avis avec commentaire :",
    reviews["review_comment_message"].notna().sum()
)

print("\nDistribution des notes :")
print(
    reviews["review_score"]
    .value_counts()
    .sort_index()
)

print("\nExemples de commentaires :")
print(
    reviews[
        ["review_score", "review_comment_message"]
    ]
    .dropna()
    .head(10)
    .to_string(index=False)
)

# Analyse temporelle

orders = pd.read_csv(
    RAW / "olist_orders_dataset.csv"
)

dates = pd.to_datetime(
    orders["order_purchase_timestamp"],
    errors="coerce"
)

print("\nPremiere commande :", dates.min())
print("Derniere commande :", dates.max())

print("\nAUDIT COMPLETED")
print("Reports saved in:", REPORTS)