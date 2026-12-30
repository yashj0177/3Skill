"""Small Streamlit frontend for the saved sentiment model."""

from pathlib import Path

import joblib
import streamlit as st


MODEL_PATH = Path(__file__).resolve().parent / "models" / "sentiment_pipeline.joblib"

st.set_page_config(page_title="Review Sentiment Analyzer", page_icon="💬", layout="centered")

st.title("💬 Review Sentiment Analyzer")
st.write("Enter a customer review and the trained model will classify it as positive, negative, or neutral.")

if not MODEL_PATH.exists():
    st.warning("The model has not been trained yet. Run `python train_model.py` first.")
    st.stop()

model = joblib.load(MODEL_PATH)
review = st.text_area(
    "Customer review",
    placeholder="Example: The product is easy to use and works better than expected.",
    height=140,
)

if st.button("Analyze sentiment", type="primary", use_container_width=True):
    if not review.strip():
        st.error("Please enter a review first.")
    else:
        prediction = model.predict([review])[0]
        probabilities = model.predict_proba([review])[0]
        confidence = max(probabilities)

        color = {"Positive": "green", "Negative": "red", "Neutral": "orange"}.get(prediction, "blue")
        st.markdown(f"### Prediction: :{color}[{prediction}]")
        st.progress(float(confidence), text=f"Confidence: {confidence:.1%}")

        st.subheader("Class probabilities")
        for label, probability in zip(model.classes_, probabilities):
            st.write(f"**{label}:** {probability:.1%}")
            st.progress(float(probability))

st.caption("Model: TF-IDF features with logistic regression")
