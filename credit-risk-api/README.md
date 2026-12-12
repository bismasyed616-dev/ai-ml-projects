# Credit Default Risk — model, evaluation and API

End-to-end tabular ML project: predict whether a credit-card client defaults next month, evaluate it the way a bank
would care about (cost, calibration, fairness), and serve it through a validated REST API.

**Data:** UCI *Default of Credit Card Clients* (30,000 clients, Taiwan 2005, 22% default rate), fetched from OpenML.
Real data, but old and from one country — this is a portfolio exercise, not a production credit model.

## Results (held-out test set, 6,000 clients, touched once)

| Model | Validation AUC | Test AUC |
|---|---|---|
| Logistic regression (baseline, L-BFGS) | 0.755 | 0.739 |
| **LightGBM (early stopping, 113 rounds)** | **0.788** | **0.767** |

Selected model, decision threshold 0.21 chosen on validation data by minimising expected cost
(assumption: a missed defaulter costs 5× a wrongly flagged good customer):

- Precision 0.43, **recall 0.64**, PR-AUC 0.54, Brier 0.138
- Expected cost = **0.53×** the cost of approving everyone
- Most important features (permutation, AUC drop): `max_delay`, `pay_0`, `utilisation` (engineered) — i.e. recent
  repayment behaviour dominates.

**Fairness audit.** `sex` is *not* a model input. Outcomes by group on the test set: recall 0.635 (male) vs 0.636
(female), AUC 0.75 vs 0.78, flag rate 34.9% vs 31.1% (actual default rate 24.0% vs 20.9%). Error rates are similar;
the small flag-rate gap tracks the real base-rate gap. Removing a feature does not guarantee fairness — proxies exist —
so this is a check, not a proof.

## What is in here
- `src/data.py` – loading, column naming, feature engineering (utilisation, repayment ratio, delay history).
- `src/metrics.py` – ROC-AUC, average precision, Brier, calibration, stratified split and permutation importance
  **implemented from scratch** (numpy/scipy) and unit-tested against hand-computed values.
- `src/models.py`, `src/train.py` – baseline vs gradient boosting, validation-only model/threshold selection, report.
- `src/api.py` – FastAPI `/predict` and `/health` with pydantic input validation.
- `tests/` – 8 tests (metrics correctness, API behaviour, input validation).
- `reports/metrics.json`, `reports/model_report.png` – calibration curve and feature importance.

## Run
```powershell
pip install -r requirements.txt
python -m src.train          # downloads data on first run, writes model.joblib + reports/
python -m pytest -q
uvicorn src.api:app          # then open http://127.0.0.1:8000/docs
```

## Honest limitations
- The cost ratio (5:1) is an assumption, not a real bank figure.
- Metrics are from a single split with one seed; no confidence intervals.
- Metrics are hand-implemented in `src/metrics.py` (no scikit-learn dependency) and unit-tested; a production codebase would normally use `sklearn.metrics`.
- No drift monitoring, no retraining pipeline, no Docker image yet.
