
import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent

# Load trained model
model = joblib.load(BASE_DIR / "models" / "fraud_detection_model.pkl")

FEATURES = list(model.feature_names_in_)

app = FastAPI(
    title="Intelligent Fraud Detection API",
    description="Machine learning API for detecting suspicious credit card transactions",
    version="1.0.0"
)


class Transaction(BaseModel):
    features: dict[str, float]


@app.get("/")
def home():
    return {
        "message": "Intelligent Fraud Detection API is running!"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict_fraud(transaction: Transaction):

    if set(transaction.features.keys()) != set(FEATURES):
        raise HTTPException(
            status_code=400,
            detail="Please provide all 30 transaction features with the correct names."
        )

    try:
        data = pd.DataFrame(
            [[transaction.features[name] for name in FEATURES]],
            columns=FEATURES
        )

        probability = float(model.predict_proba(data)[0][1])

        prediction = (
            "Fraudulent" if probability >= 0.5 else "Legitimate"
        )

        return {
            "prediction": prediction,
            "fraud_probability": round(probability, 4)
        }

    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error))
