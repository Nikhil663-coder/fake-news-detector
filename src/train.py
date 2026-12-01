"""Train and evaluate NLP models for Fake News Detection."""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from preprocess import clean_text

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "news_dataset.csv"
MODEL_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "outputs"


def load_data(path: Path) -> pd.DataFrame:
    """Load dataset, drop missing/duplicate rows, and prepare clean text."""
    df = pd.read_csv(path)
    df = df.dropna(subset=["title", "text", "label"]).drop_duplicates()
    df["content"] = (df["title"].astype(str) + " " + df["text"].astype(str)).apply(clean_text)
    df = df[df["content"].str.len() > 0].reset_index(drop=True)
    return df


def build_pipelines() -> dict[str, Pipeline]:
    """Create candidate TF-IDF + classifier pipelines."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Passive Aggressive": PassiveAggressiveClassifier(max_iter=1000, random_state=42),
    }
    return {
        name: Pipeline([
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ("clf", clf),
        ])
        for name, clf in models.items()
    }


def save_evaluation_plots(
    results: list[dict],
    best_name: str,
    y_test: pd.Series,
    best_preds,
    labels: list[str],
) -> None:
    """Save model comparison bar chart and best model confusion matrix."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    names = [r["name"] for r in results]
    accuracies = [r["accuracy"] for r in results]
    colors = ["#2563eb" if n == best_name else "#94a3b8" for n in names]

    axes[0].barh(names, accuracies, color=colors)
    axes[0].set_xlim(0, 1.08)
    axes[0].set_xlabel("Test Accuracy")
    axes[0].set_title("Model Comparison")
    for idx, acc in enumerate(accuracies):
        axes[0].text(acc + 0.015, idx, f"{acc:.2%}", va="center")

    cm = confusion_matrix(y_test, best_preds, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=axes[1], cmap="Blues", colorbar=False)
    axes[1].set_title(f"Confusion Matrix ({best_name})")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "evaluation.png", dpi=150)
    plt.close(fig)


def main() -> None:
    print(f"Loading dataset from: {DATA_PATH}")
    df = load_data(DATA_PATH)
    print(f"Samples loaded: {len(df)} | Class balance:\n{df['label'].value_counts().to_string()}\n")

    X_train, X_test, y_train, y_test = train_test_split(
        df["content"],
        df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    pipelines = build_pipelines()
    results = []
    best_name = ""
    best_score = -1.0
    best_pipeline = None
    best_preds = None

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, pos_label="FAKE")
        results.append({"name": name, "accuracy": acc, "f1_fake": f1})

        print(f"=== {name} ===")
        print(f"Accuracy: {acc:.4f} | F1 (FAKE): {f1:.4f}")
        print(classification_report(y_test, preds))

        # Prefer higher accuracy; on ties keep Logistic Regression if already selected.
        if acc > best_score:
            best_score = acc
            best_name = name
            best_pipeline = pipe
            best_preds = preds

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "fake_news_model.joblib"
    joblib.dump(best_pipeline, model_path)

    save_evaluation_plots(results, best_name, y_test, best_preds, labels=["REAL", "FAKE"])

    print(f"Best model: {best_name} (Accuracy: {best_score:.2%})")
    print(f"Saved model to: {model_path}")
    print(f"Saved evaluation plot to: {OUTPUT_DIR / 'evaluation.png'}")


if __name__ == "__main__":
    main()
