"""
train.py  -  COM774 CW2: predict CI build failures (TravisTorrent)

Trains and evaluates models on the CW1 processed data and tracks every run in MLflow.
The same script runs on your laptop and as an Azure ML job.

Pipeline iterations
  Iteration 1: all 39 features, default threshold 0.5, no class weights (baseline).
  Iteration 2: drops the features that grow with time (tr_build_number, gh_repo_age,
               gh_repo_num_commits), uses balanced class weights, and picks the
               decision threshold on the VALIDATION set (best F1).
  Iteration 3: as iteration 2, plus four project build-history features
               (outcomes of the project's earlier builds). Added because iteration 2's
               test results showed the models barely beat a simple history rule.

How to run (from the project folder)
  python src/train.py --iteration 1
  python src/train.py --iteration 2
  python src/train.py --iteration 3
  python src/train.py --iteration 1 --sample 20000      (quick test on 20,000 training rows)
"""

import argparse
import json
import os
import time

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# ---------------------------------------------------------------
# Step 1. Read the settings from the command line
# ---------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--iteration", type=int, default=1, choices=[1, 2, 3])
parser.add_argument("--data_dir", default="data/processed")
parser.add_argument("--output_dir", default="outputs")
parser.add_argument("--sample", type=int, default=0, help="use only N training rows (0 = all rows)")
parser.add_argument("--experiment", default="cw2-ci-build-failure")
args = parser.parse_args()

KEYS = ["tr_build_id", "gh_project_name", "gh_build_started_at"]
TARGET = "is_broken"
TIME_GROWING = ["tr_build_number", "gh_repo_age", "gh_repo_num_commits"]
HISTORY = ["proj_prev_broken", "proj_last5_rate", "proj_last20_rate", "proj_hist_rate"]
RANDOM_STATE = 42

os.makedirs(args.output_dir, exist_ok=True)

# The data version and code version are saved with every run (governance / lineage).
# DATA_VERSION is set by you or by the Azure ML job; GITHUB_SHA is set automatically by GitHub Actions.
data_version = os.environ.get("DATA_VERSION", "local-cw1")
code_version = os.environ.get("GITHUB_SHA", "local")

print("Iteration:", args.iteration)
print("Data version:", data_version, "| Code version:", code_version)

# ---------------------------------------------------------------
# Step 2. Load the three CW1 splits (already cleaned, split by time and scaled)
# ---------------------------------------------------------------
train = pd.read_parquet(os.path.join(args.data_dir, "train.parquet"))
val = pd.read_parquet(os.path.join(args.data_dir, "validation.parquet"))
test = pd.read_parquet(os.path.join(args.data_dir, "test.parquet"))

if args.sample > 0 and args.sample < len(train):
    # Keep the most recent rows so the sample still sits just before validation in time
    train = train.sort_values("gh_build_started_at").tail(args.sample)

print("Rows  train:", len(train), " validation:", len(val), " test:", len(test))
print("Broken rate  train: %.3f  validation: %.3f  test: %.3f"
      % (train[TARGET].mean(), val[TARGET].mean(), test[TARGET].mean()))

# ---------------------------------------------------------------
# Step 2b. Project build-history features (used as model inputs in iteration 3,
#          and by the second naive baseline in every iteration).
#          For each build we only look at the SAME project's EARLIER builds
#          (shift(1)), so the build's own outcome is never used.
#          The three splits are joined in time order first, so validation and test
#          builds can see the history that came before them, as they would in real use.
#          -1 means "no earlier build for this project yet".
# ---------------------------------------------------------------
train["split"] = "train"
val["split"] = "val"
test["split"] = "test"
all_rows = pd.concat([train, val, test])
all_rows = all_rows.sort_values(["gh_project_name", "gh_build_started_at", "tr_build_id"]).reset_index(drop=True)

past = all_rows.groupby("gh_project_name")[TARGET].shift(1)   # outcome of the previous build of the project
all_rows["proj_prev_broken"] = past
all_rows["proj_last5_rate"] = past.groupby(all_rows["gh_project_name"]).transform(
    lambda s: s.rolling(5, min_periods=1).mean())
all_rows["proj_last20_rate"] = past.groupby(all_rows["gh_project_name"]).transform(
    lambda s: s.rolling(20, min_periods=1).mean())
all_rows["proj_hist_rate"] = past.groupby(all_rows["gh_project_name"]).transform(
    lambda s: s.expanding().mean())
all_rows[HISTORY] = all_rows[HISTORY].fillna(-1)

train = all_rows[all_rows["split"] == "train"].drop(columns="split").sort_values("gh_build_started_at")
val = all_rows[all_rows["split"] == "val"].drop(columns="split").sort_values("gh_build_started_at")
test = all_rows[all_rows["split"] == "test"].drop(columns="split").sort_values("gh_build_started_at")

# ---------------------------------------------------------------
# Step 3. Choose the feature columns for this iteration
# ---------------------------------------------------------------
feature_cols = [c for c in train.columns if c not in KEYS and c != TARGET and c not in HISTORY]

if args.iteration == 3:
    feature_cols = feature_cols + HISTORY
    print("Iteration 3 added:", HISTORY)

if args.iteration >= 2:
    dropped = [c for c in TIME_GROWING if c in feature_cols]
    missing = [c for c in TIME_GROWING if c not in feature_cols]
    feature_cols = [c for c in feature_cols if c not in TIME_GROWING]
    print("Dropped time-growing features:", dropped)
    if missing:
        print("WARNING: these columns were not found, check the names:", missing)

print("Number of features:", len(feature_cols))

X_train, y_train = train[feature_cols], train[TARGET]
X_val, y_val = val[feature_cols], val[TARGET]
X_test, y_test = test[feature_cols], test[TARGET]

# Projects in the test set that never appear in training (checks generalisation to new projects)
train_projects = set(train["gh_project_name"])
new_project_rows = ~test["gh_project_name"].isin(train_projects)
print("Test rows from projects never seen in training:", int(new_project_rows.sum()))


# ---------------------------------------------------------------
# Step 4. A small helper that turns probabilities into metrics
# ---------------------------------------------------------------
def compute_metrics(y_true, prob, threshold, prefix):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        prefix + "_precision": precision_score(y_true, pred, zero_division=0),
        prefix + "_recall": recall_score(y_true, pred, zero_division=0),
        prefix + "_f1": f1_score(y_true, pred, zero_division=0),
        prefix + "_pr_auc": average_precision_score(y_true, prob),
        prefix + "_roc_auc": roc_auc_score(y_true, prob),
        prefix + "_accuracy": accuracy_score(y_true, pred),
        prefix + "_tp": int(tp),
        prefix + "_fp": int(fp),
        prefix + "_fn": int(fn),
        prefix + "_tn": int(tn),
    }


# ---------------------------------------------------------------
# Step 5. A wrapper so the saved model applies OUR threshold
#         (a plain sklearn model always uses 0.5). The deployed API and the
#         Azure ML endpoint both return a probability and a 0/1 prediction.
# ---------------------------------------------------------------
class ThresholdModel(mlflow.pyfunc.PythonModel):
    def __init__(self, model, threshold, feature_cols):
        self.model = model
        self.threshold = threshold
        self.feature_cols = feature_cols

    def predict(self, context, model_input, params=None):
        prob = self.model.predict_proba(model_input[self.feature_cols])[:, 1]
        return pd.DataFrame({
            "broken_probability": prob,
            "is_broken_prediction": (prob >= self.threshold).astype(int),
        })


# ---------------------------------------------------------------
# Step 6. Two naive baselines. Every model must beat both, otherwise it adds no value.
#   naive_prev_build:    "breaks if the previous build (Travis tr_prev_build link) broke".
#                        prev_build_status was one-hot encoded with "broken" as the dropped
#                        category, so broken = passed column is 0 AND unknown column is 0.
#   naive_project_last:  "breaks if the project's last build broke" (any branch).
# ---------------------------------------------------------------
mlflow.set_experiment(args.experiment)
summary = []


def naive_prev_build(df):
    return ((df["prev_build_status_passed"] == 0) & (df["prev_build_status_unknown"] == 0)).astype(int).values


def naive_project_last(df):
    return (df["proj_prev_broken"] == 1).astype(int).values


print()
for rule_name, rule in [("naive_prev_build", naive_prev_build), ("naive_project_last", naive_project_last)]:
    with mlflow.start_run(run_name="iter%d_%s" % (args.iteration, rule_name)):
        mlflow.set_tags({"iteration": args.iteration, "model_type": "naive_rule",
                         "data_version": data_version, "code_version": code_version})
        metrics = {}
        metrics.update(compute_metrics(y_val, rule(val), 0.5, "val"))
        metrics.update(compute_metrics(y_test, rule(test), 0.5, "test"))
        mlflow.log_metrics(metrics)
        summary.append({"model": rule_name, "threshold": 0.5, **metrics})
        print("%-24s                 val F1 %.3f                test F1 %.3f"
              % (rule_name, metrics["val_f1"], metrics["test_f1"]))

# ---------------------------------------------------------------
# Step 7. The two real models
# ---------------------------------------------------------------
if args.iteration == 1:
    class_weight = None
else:
    class_weight = "balanced"

models = {
    "logistic_regression": LogisticRegression(
        max_iter=1000, class_weight=class_weight, random_state=RANDOM_STATE),
    "hist_gradient_boosting": HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.1, class_weight=class_weight, random_state=RANDOM_STATE),
}

for name, model in models.items():
    run_name = "iter%d_%s" % (args.iteration, name)
    with mlflow.start_run(run_name=run_name):

        # 7a. Train and time it
        start = time.time()
        model.fit(X_train, y_train)
        train_seconds = time.time() - start

        # 7b. Probabilities on validation and test
        val_prob = model.predict_proba(X_val)[:, 1]
        test_prob = model.predict_proba(X_test)[:, 1]

        # 7c. Threshold: 0.5 in iteration 1; best validation F1 in iteration 2.
        #     The test set is NOT used to choose anything.
        if args.iteration == 1:
            threshold = 0.5
        else:
            best_f1 = -1
            threshold = 0.5
            for t in np.arange(0.05, 0.96, 0.01):
                f1 = f1_score(y_val, (val_prob >= t).astype(int), zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    threshold = round(float(t), 2)

        # 7d. Metrics on validation, test, and test rows from unseen projects
        metrics = {"train_seconds": train_seconds}
        metrics.update(compute_metrics(y_val, val_prob, threshold, "val"))
        metrics.update(compute_metrics(y_test, test_prob, threshold, "test"))
        if new_project_rows.sum() > 0 and y_test[new_project_rows].nunique() == 2:
            metrics.update(compute_metrics(y_test[new_project_rows], test_prob[new_project_rows.values],
                                           threshold, "test_newproj"))

        # 7e. Log everything to MLflow
        mlflow.set_tags({"iteration": args.iteration, "model_type": name,
                         "data_version": data_version, "code_version": code_version})
        mlflow.log_params({"threshold": threshold, "class_weight": str(class_weight),
                           "n_features": len(feature_cols), "n_train_rows": len(X_train)})
        mlflow.log_params({"model__" + k: v for k, v in model.get_params().items()
                           if isinstance(v, (int, float, str, bool)) or v is None})
        mlflow.log_metrics(metrics)
        mlflow.log_dict({"feature_cols": feature_cols}, "feature_cols.json")

        # 7f. Save the model (with threshold) in MLflow format, ready for Azure ML deployment
        example = X_val.head(5)
        wrapped = ThresholdModel(model, threshold, feature_cols)
        signature = mlflow.models.infer_signature(example, wrapped.predict(None, example))
        # azureml-ai-monitoring: Azure ML's no-code MLflow scoring script imports it, and the first
        # endpoint deployment crashed without it (ModuleNotFoundError: No module named 'azureml')
        mlflow.pyfunc.log_model("model", python_model=wrapped,
                                signature=signature, input_example=example,
                                extra_pip_requirements=["azureml-ai-monitoring"])

        run_id = mlflow.active_run().info.run_id
        summary.append({"model": name, "run_id": run_id, "threshold": threshold, **metrics})
        print("%-24s threshold %.2f   val F1 %.3f  PR-AUC %.3f   test F1 %.3f  PR-AUC %.3f   (%.0fs)"
              % (name, threshold, metrics["val_f1"], metrics["val_pr_auc"],
                 metrics["test_f1"], metrics["test_pr_auc"], train_seconds))

# ---------------------------------------------------------------
# Step 8. Save a summary file. The quality gate (next script) reads it.
# ---------------------------------------------------------------
summary_path = os.path.join(args.output_dir, "summary_iter%d.json" % args.iteration)
with open(summary_path, "w") as f:
    json.dump({"iteration": args.iteration, "data_version": data_version,
               "code_version": code_version, "feature_cols": feature_cols,
               "results": summary}, f, indent=2, default=float)
print("\nSaved", summary_path)