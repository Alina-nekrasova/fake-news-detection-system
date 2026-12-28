
import re
import time
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

# 1. Load ISOT dataset
fake = pd.read_csv(BASE_DIR / "Fake.csv")
real = pd.read_csv(BASE_DIR / "True.csv")

fake["label"] = 0
real["label"] = 1

data = pd.concat([fake, real], ignore_index=True)

print("Original articles:", len(data))

# 2. Remove empty and duplicate articles
data["text"] = data["text"].fillna("").astype(str)
data["title"] = data["title"].fillna("").astype(str)

data = data[data["text"].str.strip() != ""]
data = data.drop_duplicates(
    subset=["title", "text", "label"]
)
data = data.drop_duplicates(subset=["text"])

# 3. Normalize text
def clean_text(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

data["text"] = data["text"].apply(clean_text)
data = data[data["text"] != ""]

print("Articles after cleaning:", len(data))

# 4. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    data["text"],
    data["label"],
    test_size=0.2,
    random_state=42,
    stratify=data["label"]
)

# 5. TF-IDF
vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

joblib.dump(
    vectorizer,
    MODELS_DIR / "tfidf_vectorizer.joblib"
)

print("TF-IDF vectorizer saved.")

# 6. Train models
models = {
    "logistic_regression": LogisticRegression(
        max_iter=1000
    ),
    "linear_svm": LinearSVC(
        max_iter=3000
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
}

for name, model in models.items():
    print(f"\nTraining {name}...")

    start = time.time()
    model.fit(X_train_tfidf, y_train)
    duration = time.time() - start

    predictions = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    joblib.dump(
        model,
        MODELS_DIR / f"{name}.joblib"
    )

    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"Training time: {duration:.2f} seconds")

print("\nAll models and vectorizer saved!")
