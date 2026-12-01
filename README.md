# Fake News Detection (Simple NLP Project)

A beginner-friendly, end-to-end **Fake News Detection** project built in Python using classic **Natural Language Processing (NLP)** — designed to understand, train, and demo in ~20 minutes.

## How It Works (NLP Pipeline)

1. **Text Preprocessing (`src/preprocess.py`)**
   - Lowercases text, removes URLs, HTML tags, punctuation, and numbers.
   - Filters out common English stopwords (`the`, `is`, `and`, etc.).
2. **Feature Extraction (`TF-IDF`)**
   - Converts cleaned text into numerical vectors using `TfidfVectorizer` (unigrams + bigrams).
3. **Model Training & Comparison (`src/train.py`)**
   - Compares **Logistic Regression**, **Multinomial Naive Bayes**, and **Passive Aggressive Classifier** on an 80/20 stratified split.
   - Saves the best model to `models/fake_news_model.joblib` and evaluation charts to `outputs/evaluation.png`.
4. **Prediction (`src/predict.py` & `app.py`)**
   - Classifies any headline or article as `REAL` or `FAKE`, reports confidence, and highlights the top words driving the prediction.

## Project Structure

```text
fake news/
├── data/
│   └── news_dataset.csv      # Balanced sample dataset (REAL vs FAKE)
├── src/
│   ├── preprocess.py         # Text cleaning & stopword removal
│   ├── train.py              # Model training, evaluation & plots
│   └── predict.py            # CLI prediction script
├── models/                   # Saved model (.joblib) after training
├── outputs/                  # Evaluation charts (.png) after training
├── app.py                    # Streamlit web interface
└── requirements.txt          # Python dependencies
```

## Quick Start (5–20 Minutes)

### 1. Train the NLP Model
```bash
python src/train.py
```

### 2. Test via Command Line (CLI)
```bash
python src/predict.py --text "Scientists confirm new water filtration method reduces heavy metals"
```
Or run interactively:
```bash
python src/predict.py
```

### 3. Launch the Web App (Streamlit)
```bash
streamlit run app.py
```

## Extending This Project
- Swap `data/news_dataset.csv` with a larger dataset (such as Kaggle's Fake and Real News dataset) using the same `title`, `text`, `label` columns and re-run `python src/train.py`.
