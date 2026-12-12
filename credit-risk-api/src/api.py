"""FastAPI service. Run: uvicorn src.api:app --reload"""
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .data import COLUMNS, SENSITIVE, add_features

ARTIFACT = Path(__file__).resolve().parent.parent / "model.joblib"
app = FastAPI(title="Credit default risk API", version="1.0.0")
_bundle = None


def bundle():
    global _bundle
    if _bundle is None:
        if not ARTIFACT.exists():
            raise HTTPException(503, "model.joblib missing - run `python -m src.train` first")
        _bundle = joblib.load(ARTIFACT)
    return _bundle


class Applicant(BaseModel):
    limit_bal: float = Field(gt=0, description="Credit limit (NT$)")
    education: int = Field(ge=0, le=6)
    marriage: int = Field(ge=0, le=3)
    age: int = Field(ge=18, le=100)
    pay_0: int = Field(ge=-2, le=9, description="Repayment status last month (-1 paid duly, 1..9 months late)")
    pay_2: int = Field(ge=-2, le=9)
    pay_3: int = Field(ge=-2, le=9)
    pay_4: int = Field(ge=-2, le=9)
    pay_5: int = Field(ge=-2, le=9)
    pay_6: int = Field(ge=-2, le=9)
    bill_amt1: float; bill_amt2: float; bill_amt3: float
    bill_amt4: float; bill_amt5: float; bill_amt6: float
    pay_amt1: float = Field(ge=0); pay_amt2: float = Field(ge=0); pay_amt3: float = Field(ge=0)
    pay_amt4: float = Field(ge=0); pay_amt5: float = Field(ge=0); pay_amt6: float = Field(ge=0)


class Prediction(BaseModel):
    default_probability: float
    flagged_high_risk: bool
    threshold: float
    model: str


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": ARTIFACT.exists()}


@app.post("/predict", response_model=Prediction)
def predict(a: Applicant):
    b = bundle()
    row = pd.DataFrame([{**a.model_dump(), SENSITIVE: 0}])[COLUMNS]
    X = add_features(row).drop(columns=[SENSITIVE])[b["features"]]
    p = float(b["model"].predict(X)[0])
    return Prediction(default_probability=round(p, 4), flagged_high_risk=p >= b["threshold"],
                      threshold=b["threshold"], model=b["name"])
