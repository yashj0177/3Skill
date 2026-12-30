# Sentiment Analysis Notebook Guide

This file contains the same workflow in notebook-sized sections. It can be copied into a Jupyter Notebook if a `.ipynb` submission is required.

## 1. Load the data

```python
import pandas as pd

df = pd.read_csv("month_2_sentiment_analysis_dataset_10000.csv")
df.head()
df.info()
```

## 2. Clean and explore

```python
df.isna().sum()
df.duplicated().sum()
df["sentiment"].value_counts().plot(kind="bar", title="Sentiment distribution")
```

Remove missing review text and duplicate review text before training. The provided data has three nearly balanced classes.

## 3. Split the data

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    df["review_text"], df["sentiment"], test_size=0.20,
    random_state=42, stratify=df["sentiment"]
)
```

## 4. Build and tune the pipeline

```python
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
])

search = GridSearchCV(
    pipeline, {"classifier__C": [0.5, 1.0, 2.0]},
    cv=3, scoring="f1_macro", n_jobs=-1
)
search.fit(X_train, y_train)
```

## 5. Evaluate

```python
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

predictions = search.predict(X_test)
print(classification_report(y_test, predictions))
ConfusionMatrixDisplay.from_predictions(y_test, predictions)
plt.show()
```

## 6. Save the model

```python
import joblib

joblib.dump(search.best_estimator_, "models/sentiment_pipeline.joblib")
```

The `train_model.py` script runs all of these steps automatically.
