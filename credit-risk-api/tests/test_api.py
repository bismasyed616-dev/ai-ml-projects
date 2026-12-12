import pytest
from fastapi.testclient import TestClient

from src.api import ARTIFACT, app

client = TestClient(app)
GOOD = dict(limit_bal=50000, education=2, marriage=1, age=35, pay_0=0, pay_2=0, pay_3=0, pay_4=0, pay_5=0, pay_6=0,
            bill_amt1=10000, bill_amt2=9000, bill_amt3=8000, bill_amt4=7000, bill_amt5=6000, bill_amt6=5000,
            pay_amt1=3000, pay_amt2=3000, pay_amt3=3000, pay_amt4=3000, pay_amt5=3000, pay_amt6=3000)
BAD = {**GOOD, "pay_0": 3, "pay_2": 3, "pay_3": 3, "pay_amt1": 0, "pay_amt2": 0, "pay_amt3": 0}

pytestmark = pytest.mark.skipif(not ARTIFACT.exists(), reason="run `python -m src.train` first")


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_late_payer_scores_higher_than_good_payer():
    good = client.post("/predict", json=GOOD).json()
    bad = client.post("/predict", json=BAD).json()
    assert 0 <= good["default_probability"] <= 1
    assert bad["default_probability"] > good["default_probability"]
    assert bad["flagged_high_risk"] is True


def test_validation_rejects_bad_input():
    assert client.post("/predict", json={**GOOD, "age": 5}).status_code == 422
    assert client.post("/predict", json={"age": 30}).status_code == 422
