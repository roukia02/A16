from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np

app = FastAPI(title="Credit Risk Perceptron API")

np.random.seed(7)
W1 = np.random.randn(3, 4) * 0.5
b1 = np.zeros((1, 4))
W2 = np.random.randn(4, 1) * 0.5
b2 = np.zeros((1, 1))

def relu(z): return np.maximum(0, z)
def sigmoid(z): return 1 / (1 + np.exp(-z))

class ApplicantData(BaseModel):
    income: float
    debt_ratio: float
    credit_score: float

@app.get("/")
def root():
    return {"message": "Credit Risk Perceptron API is running"}

@app.post("/predict-risk")
def predict_risk(data: ApplicantData):
    X = np.array([[data.income, data.debt_ratio, data.credit_score]])
    A1 = relu(X @ W1 + b1)
    score = float(sigmoid(A1 @ W2 + b2)[0][0])
    return {
        "income": data.income,
        "debt_ratio": data.debt_ratio,
        "credit_score": data.credit_score,
        "risk_score": round(score, 4),
        "decision": "HIGH RISK" if score > 0.5 else "LOW RISK"
    }