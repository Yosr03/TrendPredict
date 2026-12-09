
from pathlib import Path
from time import perf_counter
import json

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data" / "processed"
POWERBI = ROOT / "data" / "powerbi"
METRICS = ROOT / "reports" / "metrics"
FIGURES = ROOT / "reports" / "figures"
MODELS = ROOT / "models"

for folder in [POWERBI, METRICS, FIGURES, MODELS]:
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42
LABELS = ["negative", "neutral", "positive"]

print("=" * 70)
print("TRENDPREDICT - CLASSIFICATION BENCHMARK")
print("=" * 70)

# 1. Chargement du corpus

df = pd.read_csv(PROCESSED / "reviews_nlp.csv")

for col in ["filtered_text", "stemmed_text"]:
    df[col] = df[col].fillna("").astype(str)

df = df.reset_index(drop=True)

y = df["sentiment_label"]
groups = df["order_id"]

# 2. Separation train / validation / test
# Une meme commande ne doit pas apparaitre
# dans plusieurs ensembles.

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

dev_idx, test_idx = next(
    splitter.split(df, y, groups)
)

dev = df.iloc[dev_idx].reset_index(drop=True)
test = df.iloc[test_idx].reset_index(drop=True)

inner_splitter = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=SEED
)

train_idx, val_idx = next(
    inner_splitter.split(
        dev,
        dev["sentiment_label"],
        dev["order_id"]
    )
)

train = dev.iloc[train_idx].copy()
val = dev.iloc[val_idx].copy()

assert not (
    set(train["order_id"]) & set(val["order_id"])
)
assert not (
    set(train["order_id"]) & set(test["order_id"])
)
assert not (
    set(val["order_id"]) & set(test["order_id"])
)

print("\nDATA SPLIT")
print("Train      :", len(train))
print("Validation :", len(val))
print("Test       :", len(test))
print("Order overlap: NONE")

# 3. Representations textuelles

vectorizers = {
    "BoW_binary": lambda: CountVectorizer(
        binary=True,
        min_df=3,
        max_features=20000
    ),
    "BoW_count": lambda: CountVectorizer(
        min_df=3,
        max_features=20000
    ),
    "TFIDF_unigram": lambda: TfidfVectorizer(
        min_df=3,
        max_features=20000
    ),
    "TFIDF_bigram": lambda: TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_features=30000,
        sublinear_tf=True
    )
}

# 4. Modeles de classification

classifiers = {
    "Naive_Bayes": lambda: MultinomialNB(
        alpha=0.5
    ),
    "Logistic_Regression": lambda: LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        random_state=SEED
    ),
    "Linear_SVM": lambda: LinearSVC(
        class_weight="balanced",
        random_state=SEED,
        max_iter=5000
    )
}

results = []

def evaluate(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),
        "f1_macro": f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),
        "f1_weighted": f1_score(
            y_true, y_pred,
            average="weighted",
            zero_division=0
        )
    }

# 5. Baseline

dummy = DummyClassifier(strategy="most_frequent")

dummy.fit(
    np.zeros((len(train), 1)),
    train["sentiment_label"]
)

dummy_pred = dummy.predict(
    np.zeros((len(val), 1))
)

baseline = evaluate(
    val["sentiment_label"], dummy_pred
)

results.append({
    "model": "Dummy",
    "representation": "None",
    "text_version": "None",
    "training_seconds": 0,
    **baseline
})

print("\nBASELINE")
print(baseline)

# 6. Benchmark sur validation

best_score = -1
best_config = None

def run_experiment(vec_name, model_name, text_col):
    start = perf_counter()

    pipeline = Pipeline([
        ("vectorizer", vectorizers[vec_name]()),
        ("classifier", classifiers[model_name]())
    ])

    pipeline.fit(
        train[text_col],
        train["sentiment_label"]
    )

    duration = perf_counter() - start

    predictions = pipeline.predict(val[text_col])

    scores = evaluate(
        val["sentiment_label"],
        predictions
    )

    row = {
        "model": model_name,
        "representation": vec_name,
        "text_version": text_col,
        "training_seconds": round(duration, 3),
        **scores
    }

    results.append(row)

    print(
        f"{model_name:22s} | "
        f"{vec_name:16s} | "
        f"F1 macro={scores['f1_macro']:.4f} | "
        f"Accuracy={scores['accuracy']:.4f} | "
        f"{duration:.2f}s",
        flush=True
    )

    return scores["f1_macro"]

print("\nMODEL BENCHMARK")

for vec_name in vectorizers:
    for model_name in classifiers:

        score = run_experiment(
            vec_name,
            model_name,
            "filtered_text"
        )

        if score > best_score:
            best_score = score
            best_config = (
                vec_name,
                model_name,
                "filtered_text"
            )

# 7. Comparaison avec stemming

print("\nSTEMMING EXPERIMENT")

vec_name, model_name, _ = best_config

score = run_experiment(
    vec_name,
    model_name,
    "stemmed_text"
)

if score > best_score:
    best_score = score
    best_config = (
        vec_name,
        model_name,
        "stemmed_text"
    )

benchmark = pd.DataFrame(results).sort_values(
    "f1_macro", ascending=False
)

benchmark["evaluation_set"] = "validation"

benchmark.to_csv(
    POWERBI / "ml_classification_benchmark.csv",
    index=False
)

print("\nBEST CONFIGURATION")
print(best_config)
print("Validation F1 macro:", best_score)

# 8. Reentrainement sur train + validation

vec_name, model_name, text_col = best_config

best_model = Pipeline([
    ("vectorizer", vectorizers[vec_name]()),
    ("classifier", classifiers[model_name]())
])

best_model.fit(
    dev[text_col],
    dev["sentiment_label"]
)

# 9. Evaluation finale sur test

test_pred = best_model.predict(test[text_col])

test_scores = evaluate(
    test["sentiment_label"],
    test_pred
)

print("\nFINAL TEST RESULTS")

for key, value in test_scores.items():
    print(f"{key}: {value:.4f}")

print("\nCLASSIFICATION REPORT")

print(classification_report(
    test["sentiment_label"],
    test_pred,
    labels=LABELS,
    zero_division=0
))

report = classification_report(
    test["sentiment_label"],
    test_pred,
    labels=LABELS,
    output_dict=True,
    zero_division=0
)

class_metrics = pd.DataFrame([
    {"sentiment": label, **report[label]}
    for label in LABELS
])

class_metrics.to_csv(
    POWERBI / "ml_classification_by_class.csv",
    index=False
)

# 10. Matrice de confusion

cm = confusion_matrix(
    test["sentiment_label"],
    test_pred,
    labels=LABELS
)

cm_rows = []

for i, actual in enumerate(LABELS):
    for j, predicted in enumerate(LABELS):
        cm_rows.append({
            "actual": actual,
            "predicted": predicted,
            "count": int(cm[i, j])
        })

pd.DataFrame(cm_rows).to_csv(
    POWERBI / "ml_confusion_matrix.csv",
    index=False
)

plt.figure(figsize=(7, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=LABELS,
    yticklabels=LABELS
)

plt.xlabel("Predicted sentiment")
plt.ylabel("Actual rating-based label")
plt.title("TrendPredict - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    FIGURES / "03_confusion_matrix.png",
    dpi=160
)

plt.close()

# 11. Graphique comparatif

plot_df = benchmark.copy()

plot_df["configuration"] = (
    plot_df["model"] + " | "
    + plot_df["representation"] + " | "
    + plot_df["text_version"]
)

plt.figure(figsize=(12, 9))

sns.barplot(
    data=plot_df,
    x="f1_macro",
    y="configuration"
)

plt.title("Classification Benchmark - Validation")
plt.xlabel("Macro F1-score")
plt.ylabel("")
plt.xlim(0, 1)
plt.tight_layout()

plt.savefig(
    FIGURES / "04_classification_benchmark.png",
    dpi=160
)

plt.close()

# 12. Export des predictions de test

predictions = test[[
    "review_key",
    "order_id",
    "sentiment_label"
]].copy()

predictions["predicted_sentiment"] = test_pred

predictions["correct_prediction"] = (
    predictions["sentiment_label"]
    == predictions["predicted_sentiment"]
).astype(int)

predictions["evaluation_set"] = "test"

predictions.to_csv(
    POWERBI / "ml_test_predictions.csv",
    index=False
)

# 13. Export du modele et des metriques

joblib.dump(
    best_model,
    MODELS / "sentiment_classifier.joblib"
)

summary = {
    "best_model": model_name,
    "best_representation": vec_name,
    "text_version": text_col,
    "validation_f1_macro": best_score,
    "train_size": len(train),
    "validation_size": len(val),
    "test_size": len(test),
    "test_metrics": test_scores
}

with open(
    METRICS / "classification_summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

pd.DataFrame([{
    "model": model_name,
    "representation": vec_name,
    "text_version": text_col,
    "evaluation_set": "test",
    **test_scores
}]).to_csv(
    POWERBI / "ml_final_test_metrics.csv",
    index=False
)

print("\nCLASSIFICATION COMPLETED")
print("Model saved:", MODELS)
print("Power BI exports:", POWERBI)
print("Figures saved:", FIGURES)
