"""CLI predictor for Fake News Detection."""

import argparse
import math
from pathlib import Path
import joblib
import numpy as np

from preprocess import clean_text

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "fake_news_model.joblib"


def predict_news(text: str, model=None) -> dict:
    """Predict whether a news headline/article is REAL or FAKE."""
    if model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained model not found at {MODEL_PATH}. Run 'python src/train.py' first."
            )
        model = joblib.load(MODEL_PATH)

    cleaned = clean_text(text)
    if not cleaned:
        return {
            "label": "UNKNOWN",
            "confidence": 0.0,
            "top_keywords": [],
            "cleaned_text": "",
        }

    prediction = model.predict([cleaned])[0]

    # Compute confidence score
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([cleaned])[0]
        confidence = float(np.max(probs))
    elif hasattr(model, "decision_function"):
        score = float(model.decision_function([cleaned])[0])
        confidence = 1.0 / (1.0 + math.exp(-abs(score)))
    else:
        confidence = 1.0

    # Extract top contributing n-grams if linear model
    top_keywords = []
    tfidf = model.named_steps.get("tfidf")
    clf = model.named_steps.get("clf")
    if tfidf is not None and hasattr(clf, "coef_"):
        vec = tfidf.transform([cleaned])
        feature_names = tfidf.get_feature_names_out()
        coefs = clf.coef_[0]
        classes = list(clf.classes_)
        pred_sign = 1.0 if prediction == classes[1] else -1.0

        nonzero_idx = vec.nonzero()[1]
        contributions = [
            (feature_names[i], float(vec[0, i] * coefs[i] * pred_sign))
            for i in nonzero_idx
        ]
        contributions.sort(key=lambda x: x[1], reverse=True)
        top_keywords = [word for word, score in contributions[:5] if score > 0]

    return {
        "label": prediction,
        "confidence": confidence,
        "top_keywords": top_keywords,
        "cleaned_text": cleaned,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict whether news text is REAL or FAKE.")
    parser.add_argument("--text", type=str, help="News headline or article text to classify.")
    args = parser.parse_args()

    model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

    if args.text:
        result = predict_news(args.text, model=model)
        print(f"Prediction : {result['label']}")
        print(f"Confidence : {result['confidence']:.2%}")
        if result["top_keywords"]:
            print(f"Key signals: {', '.join(result['top_keywords'])}")
        return

    print("Fake News Detector (type 'quit' to exit)")
    while True:
        user_input = input("\nPaste news headline/article: ").strip()
        if user_input.lower() in {"quit", "exit", "q"}:
            break
        result = predict_news(user_input, model=model)
        print(f"Prediction : {result['label']} ({result['confidence']:.2%} confidence)")
        if result["top_keywords"]:
            print(f"Key signals: {', '.join(result['top_keywords'])}")


if __name__ == "__main__":
    main()
