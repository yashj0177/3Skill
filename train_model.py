"""Train and evaluate a simple sentiment-analysis pipeline.

Run with:
    python train_model.py

The script creates the models/ folder and saves the best complete pipeline
so the Streamlit app can make predictions without retraining.
"""

from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "month_2_sentiment_analysis_dataset_10000.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    # Remove only fully duplicated records. Some different records intentionally
    # share a review template, so dropping by review_text would discard most data.
    df = df.drop_duplicates()
    df = df.dropna(subset=["review_text", "sentiment"])
    df["review_text"] = df["review_text"].astype(str).str.strip()
    df = df[df["review_text"].ne("")]

    print(f"Using {len(df):,} reviews")
    print("\nClass distribution:")
    print(df["sentiment"].value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        df["review_text"],
        df["sentiment"],
        test_size=0.20,
        random_state=42,
        stratify=df["sentiment"],
    )

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                ),
            ),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    search = GridSearchCV(
        pipeline,
        {"classifier__C": [0.5, 1.0, 2.0]},
        cv=3,
        scoring="f1_macro",
        n_jobs=-1,
    )
    search.fit(X_train, y_train)

    model = search.best_estimator_
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, output_dict=True)

    print(f"\nBest parameters: {search.best_params_}")
    print(f"Test accuracy: {accuracy:.3f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions))

    joblib.dump(model, MODEL_DIR / "sentiment_pipeline.joblib")

    labels = list(model.classes_)
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    plt.figure(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Sentiment Confusion Matrix")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    metrics = {
        "rows_used": len(df),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "best_parameters": search.best_params_,
        "accuracy": accuracy,
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "classes": labels,
    }
    (REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved model to {MODEL_DIR / 'sentiment_pipeline.joblib'}")


if __name__ == "__main__":
    main()
