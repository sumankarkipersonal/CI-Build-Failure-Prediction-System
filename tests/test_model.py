"""
test_model.py  -  COM774 CW2: model behaviour tests (run with pytest)

Loads the model that train.py saved in MLflow (the best iteration-3 model by validation
PR-AUC) and checks how it behaves, not just its score. Idea based on Breck et al. (2017),
"The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction".

  Local:  pytest tests/test_model.py -v
  Other model:  set MODEL_URI, e.g.  $env:MODEL_URI = "models:/ci-build-failure-model/1"
"""

import json
import os
import time

import mlflow.pyfunc
import numpy as np
import pandas as pd
import pytest

DATA_DIR = os.environ.get("DATA_DIR", "data/processed")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "outputs")
ITERATION = int(os.environ.get("ITERATION", "3"))

# ---------------------------------------------------------------
# 1. Find which model to test: MODEL_URI if given, otherwise the best model
#    (by validation PR-AUC, same rule as the quality gate) from train.py's summary
# ---------------------------------------------------------------
with open(os.path.join(OUTPUT_DIR, "summary_iter%d.json" % ITERATION)) as f:
    summary = json.load(f)
candidates = [r for r in summary["results"] if not r["model"].startswith("naive")]
best = candidates[0]
for r in candidates:
    if r["val_pr_auc"] > best["val_pr_auc"]:
        best = r

MODEL_URI = os.environ.get("MODEL_URI", "runs:/%s/model" % best["run_id"])
THRESHOLD = best["threshold"]
FEATURES = summary["feature_cols"]

model = mlflow.pyfunc.load_model(MODEL_URI)

# ---------------------------------------------------------------
# 2. Build a realistic input: 2,000 test-period builds with their history features
#    (history is worked out inside this sample, which is enough for behaviour tests)
# ---------------------------------------------------------------
sample = pd.read_parquet(os.path.join(DATA_DIR, "test.parquet"))
sample = sample.sort_values("gh_build_started_at").head(2000).reset_index(drop=True)
past = sample.groupby("gh_project_name")["is_broken"].shift(1)
sample["proj_prev_broken"] = past
sample["proj_last5_rate"] = past.groupby(sample["gh_project_name"]).transform(lambda s: s.rolling(5, min_periods=1).mean())
sample["proj_last20_rate"] = past.groupby(sample["gh_project_name"]).transform(lambda s: s.rolling(20, min_periods=1).mean())
sample["proj_hist_rate"] = past.groupby(sample["gh_project_name"]).transform(lambda s: s.expanding().mean())
for col in ["proj_prev_broken", "proj_last5_rate", "proj_last20_rate", "proj_hist_rate"]:
    sample[col] = sample[col].fillna(-1)

X = sample[FEATURES]


# ---------- Output contract ----------
def test_output_has_expected_columns_and_rows():
    out = model.predict(X)
    assert list(out.columns) == ["broken_probability", "is_broken_prediction"]
    assert len(out) == len(X)


def test_probabilities_are_between_0_and_1():
    prob = model.predict(X)["broken_probability"]
    assert prob.between(0, 1).all()


def test_prediction_uses_the_tuned_threshold():
    out = model.predict(X)
    expected = (out["broken_probability"] >= THRESHOLD).astype(int)
    assert (out["is_broken_prediction"] == expected).all()


def test_same_input_gives_same_output():
    first = model.predict(X)["broken_probability"].to_numpy()
    second = model.predict(X)["broken_probability"].to_numpy()
    assert np.array_equal(first, second)


# ---------- Robustness of the input handling ----------
def test_column_order_does_not_matter():
    shuffled = X[list(reversed(FEATURES))]
    a = model.predict(X)["broken_probability"].to_numpy()
    b = model.predict(shuffled)["broken_probability"].to_numpy()
    assert np.allclose(a, b)


def test_missing_feature_is_rejected():
    with pytest.raises(Exception):
        model.predict(X.drop(columns=["proj_last5_rate"]))


# ---------- Directional expectations (does it behave sensibly?) ----------
def test_recent_project_failures_raise_risk():
    calm = X.copy()
    calm[["proj_prev_broken", "proj_last5_rate", "proj_last20_rate"]] = 0.0
    failing = X.copy()
    failing[["proj_prev_broken", "proj_last5_rate", "proj_last20_rate"]] = 1.0
    p_calm = model.predict(calm)["broken_probability"].mean()
    p_failing = model.predict(failing)["broken_probability"].mean()
    assert p_failing > p_calm + 0.10, "risk should rise clearly after recent failures"


def test_broken_builds_score_higher_than_passed_builds():
    prob = model.predict(X)["broken_probability"]
    y = sample["is_broken"]
    assert prob[y == 1].mean() > prob[y == 0].mean()


# ---------- Performance (serving constraint) ----------
def test_scores_1000_builds_in_under_2_seconds():
    batch = X.head(1000)
    start = time.time()
    model.predict(batch)
    seconds = time.time() - start
    assert seconds < 2.0, "took %.2fs for 1,000 builds" % seconds
