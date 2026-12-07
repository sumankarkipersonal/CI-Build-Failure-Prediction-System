"""
test_api.py  -  COM774 CW2: integration tests for the prediction API

Tests the parts working TOGETHER: HTTP request -> security -> input validation ->
MLflow model -> threshold -> response -> prediction log. Uses FastAPI's TestClient,
so no server needs to be running. The model is the one in app/model (the deployed model).

  pytest tests/test_api.py -v
"""

import json
import os
import sys

import mlflow.pyfunc
import pandas as pd

# Settings for the test run (set BEFORE the app is imported, because it reads them on start-up)
os.environ.setdefault("API_KEY", "test-key")
os.environ["PREDICTION_LOG"] = "logs/test_predictions.jsonl"   # keep test traffic out of the real log

# Make the project folder importable, so "from app.main import app" works from tests/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402
from app.main import app, FEATURES  # noqa: E402

client = TestClient(app)
GOOD_KEY = {"x-api-key": os.environ["API_KEY"]}
EXAMPLE = client.get("/example").json()
ONE_BUILD = EXAMPLE["builds"][0]


def post(body, headers=GOOD_KEY):
    return client.post("/predict", json=body, headers=headers)


# ---------- 1. Service and contract ----------
def test_health_reports_the_loaded_model():
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["n_features"] == 40
    assert body["threshold"] is not None


def test_example_contains_every_feature():
    assert len(EXAMPLE["builds"]) >= 1
    assert set(ONE_BUILD.keys()) == set(FEATURES)


# ---------- 2. End-to-end prediction ----------
def test_predict_end_to_end():
    response = post(EXAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert len(body["predictions"]) == len(EXAMPLE["builds"])
    for p in body["predictions"]:
        assert 0 <= p["broken_probability"] <= 1
        assert p["is_broken_prediction"] == int(p["broken_probability"] >= body["threshold"])


def test_api_gives_same_answer_as_the_model_file():
    # The serving layer must not change the model's output (training/serving consistency)
    api_prob = post({"builds": [ONE_BUILD]}).json()["predictions"][0]["broken_probability"]
    model = mlflow.pyfunc.load_model(os.environ.get("MODEL_PATH", "app/model"))
    direct = pd.DataFrame([ONE_BUILD])[FEATURES]
    direct_prob = float(model.predict(direct)["broken_probability"].iloc[0])
    assert abs(api_prob - direct_prob) < 0.0001


def test_full_batch_of_1000_builds():
    response = post({"builds": [ONE_BUILD] * 1000})
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 1000
    assert response.json()["latency_ms"] < 2000


def test_every_scored_build_is_logged_for_monitoring():
    log = os.environ["PREDICTION_LOG"]
    before = sum(1 for _ in open(log)) if os.path.exists(log) else 0
    post({"builds": [ONE_BUILD] * 3})
    after = sum(1 for _ in open(log))
    assert after == before + 3
    with open(log) as f:
        last = json.loads(f.readlines()[-1])
    assert "broken_probability" in last and "time" in last


# ---------- 3. Security ----------
def test_wrong_key_is_rejected():
    assert post(EXAMPLE, headers={"x-api-key": "wrong"}).status_code == 401


def test_missing_key_is_rejected():
    assert post(EXAMPLE, headers={}).status_code == 401


# ---------- 4. Bad input is rejected with a clear reason ----------
def test_missing_feature_is_named_in_the_error():
    build = dict(ONE_BUILD)
    del build["proj_last5_rate"]
    response = post({"builds": [build]})
    assert response.status_code == 422
    assert "proj_last5_rate" in response.json()["detail"]["missing"]


def test_blank_value_is_rejected():
    build = dict(ONE_BUILD)
    build["gh_sloc_log"] = None
    assert post({"builds": [build]}).status_code == 422


def test_text_value_is_rejected():
    build = dict(ONE_BUILD)
    build["gh_sloc_log"] = "abc"
    assert post({"builds": [build]}).status_code == 422


def test_flag_must_be_a_whole_number():
    build = dict(ONE_BUILD)
    build["gh_is_pr"] = 0.5
    assert post({"builds": [build]}).status_code == 422


def test_empty_request_is_rejected():
    assert post({"builds": []}).status_code == 400


def test_too_many_builds_is_rejected():
    assert post({"builds": [ONE_BUILD] * 1001}).status_code == 413
