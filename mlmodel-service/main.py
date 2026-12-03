from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="Ad Sales Prediction API")
model = joblib.load("model.joblib")


class PredictionRequest(BaseModel):
    tv_budget: float


class PredictionResponse(BaseModel):
    predicted_sales: float


@app.get("/")
def root():
    return {"message": "Ad Sales Prediction API", "docs": "/docs"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    pred = model.predict(np.array([[request.tv_budget]]))[0]
    return {"predicted_sales": float(pred)}


@app.get("/health")
def health():
    return {"status": "healthy"}