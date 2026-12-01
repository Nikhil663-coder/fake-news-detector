"""Streamlit web app for Fake News Detection."""

import sys
from pathlib import Path
import joblib
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from predict import MODEL_PATH, predict_news  # noqa: E402

st.set_page_config(page_title="Fake News Detector (NLP)", page_icon="📰", layout="centered")

st.title("📰 Fake News Detector")
st.caption("Simple NLP classification pipeline using TF-IDF + scikit-learn")

if not MODEL_PATH.exists():
    st.error("Model not found! Please run `python src/train.py` in your terminal first.")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

SAMPLE_REAL = (
    "Central Bank Holds Interest Rates Steady Amid Cooling Inflation. "
    "The central bank announced on Wednesday that it will keep its benchmark "
    "interest rate unchanged following three consecutive months of moderating consumer price growth."
)
SAMPLE_FAKE = (
    "SHOCKING: Scientists Admit Gravity Is Fake and Objects Fall Because of WiFi Signals! "
    "Viral blog posts claim textbooks invented gravity and routers pull objects downward."
)

col1, col2 = st.columns(2)
with col1:
    if st.button("Load Real News Sample", use_container_width=True):
        st.session_state["news_input"] = SAMPLE_REAL
with col2:
    if st.button("Load Fake News Sample", use_container_width=True):
        st.session_state["news_input"] = SAMPLE_FAKE

news_text = st.text_area(
    "Paste a news headline or article:",
    key="news_input",
    height=150,
    placeholder="Enter news text here...",
)

if st.button("Check News", type="primary", use_container_width=True):
    if not news_text.strip():
        st.warning("Please enter some news text first.")
    else:
        result = predict_news(news_text, model=model)
        label = result["label"]
        confidence = result["confidence"]

        if label == "REAL":
            st.success(f"Prediction: **REAL NEWS** ({confidence:.1%} confidence)")
        elif label == "FAKE":
            st.error(f"Prediction: **FAKE NEWS** ({confidence:.1%} confidence)")
        else:
            st.info("Could not extract enough valid words from the input.")

        if result["top_keywords"]:
            st.markdown("**Top contributing words/phrases:** " + ", ".join(f"`{w}`" for w in result["top_keywords"]))

        with st.expander("See cleaned NLP text"):
            st.write(result["cleaned_text"] or "(empty)")

eval_img = ROOT_DIR / "outputs" / "evaluation.png"
if eval_img.exists():
    with st.expander("Model Evaluation & Confusion Matrix"):
        st.image(str(eval_img), use_container_width=True)
