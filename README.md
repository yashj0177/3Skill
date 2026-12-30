# Review Sentiment Analyzer

A beginner-friendly NLP project that classifies customer reviews as **Positive**, **Negative**, or **Neutral**.

The project uses a small, explainable machine-learning workflow:

1. Load and clean the CSV dataset.
2. Check the sentiment distribution and review lengths.
3. Convert review text into TF-IDF features.
4. Train logistic regression.
5. Use 3-fold cross-validation and a small grid search for the `C` parameter.
6. Evaluate the best model on a held-out test set.
7. Save the full pipeline and use it in a simple Streamlit app.

## Project files

```text
.
├── month_2_sentiment_analysis_dataset_10000.csv
├── train_model.py
├── app.py
├── requirements.txt
├── models/
└── reports/
```

`train_model.py` creates the `models/` and `reports/` folders when it runs. The saved pipeline includes both the TF-IDF vectorizer and classifier, so the app does not retrain on startup.

## Setup

Create and activate a virtual environment if desired, then install the dependencies:

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Train and evaluate

```bash
python train_model.py
```

This creates:

- `models/sentiment_pipeline.joblib` — the saved model pipeline
- `reports/confusion_matrix.png` — the confusion matrix
- `reports/metrics.json` — test metrics and selected parameters

## Run the frontend

After training, start the app:

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit, enter a review, and click **Analyze sentiment**.

## Why these choices?

- **TF-IDF** gives more importance to useful words while reducing the effect of very common words.
- **Unigrams and bigrams** allow the model to use both single words and short phrases such as “not good.”
- **Logistic regression** is fast, interpretable, and provides class probabilities for the frontend.
- **Cross-validation and grid search** provide a basic, reliable way to select the regularization strength.
- The dataset is already balanced across the three classes, so no special class balancing is needed.

The provided dataset contains 10,000 records but only 300 unique review-text templates. The training script keeps all records and removes only exact duplicate rows. This is worth mentioning when discussing the evaluation result: repeated templates make the test task easier than completely new real-world reviews.

## Limitations

This is intentionally a basic traditional NLP project. It does not use deep learning, external APIs, or a large language model. Predictions can still be uncertain for reviews that are very short, sarcastic, or unlike the training data.
