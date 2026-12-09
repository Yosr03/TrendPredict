
from pathlib import Path
import re
import html
import json
import unicodedata

import pandas as pd
from nltk.corpus import stopwords
from nltk.stem.snowball import PortugueseStemmer

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
POWERBI = ROOT / "data" / "powerbi"
METRICS = ROOT / "reports" / "metrics"

for folder in [PROCESSED, POWERBI, METRICS]:
    folder.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("TRENDPREDICT - DATA PREPARATION")
print("=" * 70)

# 1. Chargement des avis

reviews = pd.read_csv(
    RAW / "olist_order_reviews_dataset.csv"
)

initial_count = len(reviews)

reviews = reviews.drop_duplicates().copy()

reviews["review_creation_date"] = pd.to_datetime(
    reviews["review_creation_date"], errors="coerce"
)

reviews["review_answer_timestamp"] = pd.to_datetime(
    reviews["review_answer_timestamp"], errors="coerce"
)

# Identifiant technique unique pour chaque ligne d'avis
reviews["review_key"] = range(1, len(reviews) + 1)

# 2. Creation des labels a partir des notes

def get_sentiment(score):
    if score >= 4:
        return "positive"
    elif score == 3:
        return "neutral"
    return "negative"

reviews["sentiment_label"] = (
    reviews["review_score"].apply(get_sentiment)
)

reviews["has_comment"] = (
    reviews["review_comment_message"]
    .fillna("")
    .str.strip()
    .ne("")
)

reviews["review_month"] = (
    reviews["review_creation_date"]
    .dt.to_period("M")
    .astype(str)
)

# 3. Selection des avis textuels

text_reviews = reviews[
    reviews["has_comment"]
].copy()

text_reviews["original_text"] = (
    text_reviews["review_comment_message"]
    .astype(str)
)

# 4. Preparation NLP en portugais

stop_words = set(stopwords.words("portuguese"))

negations = {
    "não", "nao", "nem", "nunca",
    "jamais", "sem", "nada"
}

stop_words = stop_words - negations

stemmer = PortugueseStemmer()

def clean_text(text):
    text = html.unescape(str(text))
    text = unicodedata.normalize("NFC", text)
    text = text.lower()

    # Suppression des URL et balises HTML
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)

    # Conservation des lettres portugaises
    text = re.sub(r"[^a-zà-öø-ÿ\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text

def remove_stopwords(text):
    tokens = text.split()

    tokens = [
        token for token in tokens
        if token not in stop_words
        and len(token) > 1
    ]

    return " ".join(tokens)

def apply_stemming(text):
    return " ".join(
        stemmer.stem(token)
        for token in text.split()
    )

text_reviews["clean_text"] = (
    text_reviews["original_text"].apply(clean_text)
)

text_reviews["filtered_text"] = (
    text_reviews["clean_text"].apply(remove_stopwords)
)

text_reviews["stemmed_text"] = (
    text_reviews["filtered_text"].apply(apply_stemming)
)

text_reviews["word_count"] = (
    text_reviews["clean_text"].str.split().str.len()
)

text_reviews["character_count"] = (
    text_reviews["original_text"].str.len()
)

# 5. Suppression des textes devenus vides

before_filter = len(text_reviews)

text_reviews = text_reviews[
    text_reviews["filtered_text"].str.strip().ne("")
].copy()

# 6. Export du corpus NLP

columns = [
    "review_key",
    "review_id",
    "order_id",
    "review_score",
    "sentiment_label",
    "review_creation_date",
    "review_month",
    "original_text",
    "clean_text",
    "filtered_text",
    "stemmed_text",
    "word_count",
    "character_count"
]

text_reviews[columns].to_csv(
    PROCESSED / "reviews_nlp.csv",
    index=False,
    encoding="utf-8-sig"
)

# 7. Export de tous les avis pour Power BI

reviews.to_csv(
    POWERBI / "fact_reviews.csv",
    index=False,
    encoding="utf-8-sig"
)

# 8. Rapport de preparation

summary = {
    "initial_reviews": initial_count,
    "reviews_after_deduplication": len(reviews),
    "reviews_with_comment": before_filter,
    "removed_empty_after_cleaning": (
        before_filter - len(text_reviews)
    ),
    "final_nlp_corpus": len(text_reviews),
    "average_word_count": round(
        float(text_reviews["word_count"].mean()), 2
    ),
    "stopwords_count": len(stop_words),
    "sentiment_distribution": {
        str(k): int(v)
        for k, v in text_reviews[
            "sentiment_label"
        ].value_counts().items()
    }
}

with open(
    METRICS / "preparation_summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4, ensure_ascii=False)

print("\nPREPARATION SUMMARY")

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nSENTIMENT DISTRIBUTION - NLP CORPUS")

print(
    text_reviews["sentiment_label"]
    .value_counts()
    .to_string()
)

print("\nEXAMPLES BEFORE AND AFTER NLP")

for _, row in text_reviews.head(5).iterrows():
    print("\nOriginal :", row["original_text"])
    print("Clean    :", row["clean_text"])
    print("Filtered :", row["filtered_text"])
    print("Stemmed  :", row["stemmed_text"])
    print("Label    :", row["sentiment_label"])

print("\nPREPARATION COMPLETED")
print("NLP corpus:", PROCESSED / "reviews_nlp.csv")
print("Power BI:", POWERBI / "fact_reviews.csv")
