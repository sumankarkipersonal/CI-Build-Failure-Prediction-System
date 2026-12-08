"""
main.py  -  COM774 CW2: prediction API (FastAPI) serving the registered MLflow model

Endpoints
  GET  /health    is the service up, which model version, which threshold
  GET  /example   a real example request body you can paste into /predict
  POST /predict   score up to 1,000 builds (needs the x-api-key header)

Run locally (from the project folder, .venv311 active)
  mlflow artifacts download --artifact-uri models:/ci-build-failure-model/1 --dst-path app/model
  uvicorn app.main:app --reload
  then open http://127.0.0.1:8000/docs

Settings (environment variables, so Docker and Azure can change them without code changes)
  MODEL_PATH      folder with the downloaded MLflow model   (default app/model)
  MODEL_VERSION   registry version, shown in responses      (default 1)
  API_KEY         key that callers must send                (default local-dev-key)
  PREDICTION_LOG  where each scored build is logged for drift monitoring (default logs/predictions.jsonl)
"""

import json
import os
import time
from datetime import datetime, timezone

import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

MODEL_PATH = os.environ.get("MODEL_PATH", "app/model")
MODEL_VERSION = os.environ.get("MODEL_VERSION", "1")
API_KEY = os.environ.get("API_KEY", "local-dev-key")
LOG_PATH = os.environ.get("PREDICTION_LOG", "logs/predictions.jsonl")
MAX_BATCH = 1000

# ---------------------------------------------------------------
# Step 1. Load the model once, when the service starts
# ---------------------------------------------------------------
model = mlflow.pyfunc.load_model(MODEL_PATH)

# The model's saved input schema tells us the 40 feature names and their types
schema = model.metadata.get_input_schema()
FEATURES = [spec.name for spec in schema.inputs]
INTEGER_FEATURES = [spec.name for spec in schema.inputs
                    if getattr(spec.type, "name", str(spec.type)) in ("long", "integer")]

# The tuned threshold lives inside our ThresholdModel wrapper
try:
    THRESHOLD = model.unwrap_python_model().threshold
except Exception:
    THRESHOLD = None

# A real example input, saved by train.py with the model
EXAMPLE_ROWS = []
try:
    with open(os.path.join(MODEL_PATH, "input_example.json")) as f:
        example = json.load(f)
    if "dataframe_split" in example:
        example = example["dataframe_split"]
    EXAMPLE_ROWS = [dict(zip(example["columns"], row)) for row in example["data"]]
except Exception:
    pass

app = FastAPI(title="CI Build Failure Predictor",
              description="COM774 CW2 - predicts whether a CI build will break before it runs")


class PredictRequest(BaseModel):
    builds: list[dict]


# ---------------------------------------------------------------
# Step 2. Endpoints
# ---------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION,
            "threshold": THRESHOLD, "n_features": len(FEATURES)}


@app.get("/example")
def get_example():
    return {"builds": EXAMPLE_ROWS[:2]}


@app.post("/predict")
def predict(request: PredictRequest, x_api_key: str | None = Header(default=None)):
    # 2a. Security: reject callers without the right key
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")

    # 2b. Size limits (a serving constraint: very large batches belong in batch scoring)
    if len(request.builds) == 0:
        raise HTTPException(status_code=400, detail="No builds sent")
    if len(request.builds) > MAX_BATCH:
        raise HTTPException(status_code=413, detail="At most %d builds per request" % MAX_BATCH)

    # 2c. Input validation: every feature present, no blanks, whole numbers where expected
    df = pd.DataFrame(request.builds)
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise HTTPException(status_code=422, detail={"error": "missing features", "missing": missing})
    df = df[FEATURES]
    if df.isnull().any().any():
        blank = df.columns[df.isnull().any()].tolist()
        raise HTTPException(status_code=422, detail={"error": "blank values", "columns": blank})
    try:
        df = df.astype(float)
    except (ValueError, TypeError):
        raise HTTPException(status_code=422, detail="All feature values must be numbers")
    for col in INTEGER_FEATURES:
        if not (df[col] % 1 == 0).all():
            raise HTTPException(status_code=422, detail="%s must be a whole number (0/1)" % col)
        df[col] = df[col].astype("int64")

    # 2d. Score and time it
    start = time.time()
    out = model.predict(df)
    latency_ms = (time.time() - start) * 1000

    # 2e. Log each scored build for drift monitoring (inputs + output, no personal data).
    #     Built for all rows at once (vectorised): the load test showed a row-by-row loop
    #     cost about 37 ms per 100-build request; this takes about 3 ms.
    #     Written in one call so several worker processes can share the file safely.
    os.makedirs(os.path.dirname(LOG_PATH) or ".", exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    records = df.astype(float).assign(broken_probability=out["broken_probability"].to_numpy()).to_dict(orient="records")
    lines = [json.dumps({"time": now, "model_version": MODEL_VERSION, **r}) for r in records]
    with open(LOG_PATH, "a") as f:
        f.write("\n".join(lines) + "\n")

    predictions = [{"broken_probability": round(float(p), 4), "is_broken_prediction": int(y)}
                   for p, y in zip(out["broken_probability"], out["is_broken_prediction"])]

    return {"model_version": MODEL_VERSION, "threshold": THRESHOLD,
            "latency_ms": round(latency_ms, 1), "predictions": predictions}
