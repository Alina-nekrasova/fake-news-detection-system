
import re
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI(title="Fake News Detector")

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

# Load TF-IDF vectorizer and trained models
vectorizer = joblib.load(
    MODELS_DIR / "tfidf_vectorizer.joblib"
)

models = {
    "logistic_regression": joblib.load(
        MODELS_DIR / "logistic_regression.joblib"
    ),
    "linear_svm": joblib.load(
        MODELS_DIR / "linear_svm.joblib"
    ),
    "random_forest": joblib.load(
        MODELS_DIR / "random_forest.joblib"
    )
}


class NewsRequest(BaseModel):
    text: str
    model: str = "random_forest"


def clean_text(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/style.css")
def stylesheet():
    return FileResponse(
        BASE_DIR / "style.css",
        media_type="text/css"
    )


@app.get("/script.js")
def javascript():
    return FileResponse(
        BASE_DIR / "script.js",
        media_type="application/javascript"
    )


@app.post("/predict")
def predict(request: NewsRequest):
    text = clean_text(request.text)

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Please enter a news article."
        )

    if request.model not in models:
        raise HTTPException(
            status_code=400,
            detail="Unknown machine learning model."
        )

    # Convert text into TF-IDF features
    features = vectorizer.transform([text])

    # Predict article class
    prediction = models[request.model].predict(features)[0]

    label = "Real News" if prediction == 1 else "Fake News"

    return {
        "prediction": label,
        "model": request.model
    }
