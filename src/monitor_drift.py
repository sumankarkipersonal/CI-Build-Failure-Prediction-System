"""
monitor_drift.py  -  COM774 CW2: monitoring (data drift + model performance) and retraining trigger

Treats each month after training (Nov 2015 - Aug 2016) as a batch of "production" builds and
compares it with the training data:
  1. Data drift:   Population Stability Index (PSI) for every numeric feature
                   (PSI < 0.1 stable, 0.1-0.2 moderate, > 0.2 significant drift)
  2. Label drift:  the broken rate of the month vs training
  3. Performance:  F1 and PR-AUC of the DEPLOYED model (app/model) on that month,
                   because CI outcomes become known minutes after each build
Decision rule (retraining trigger):
  RETRAIN if F1 falls more than 0.05 below the F1 the quality gate approved,
          or 3 or more features show significant drift (PSI > 0.2) in the latest month.
Results go to MLflow (experiment cw2-monitoring), outputs/drift_report.csv and .png,
and outputs/monitor_decision.json. Exit code 0 = healthy, 1 = retraining needed.

  python src/monitor_drift.py
"""

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import mlflow.pyfunc  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, f1_score  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", default="data/processed")
parser.add_argument("--model_path", default="app/model")
parser.add_argument("--output_dir", default="outputs")
parser.add_argument("--approved_f1", type=float, default=0.641, help="test F1 the quality gate approved")
parser.add_argument("--experiment", default="cw2-monitoring")
args = parser.parse_args()

PSI_DRIFT = 0.2
MAX_F1_DROP = 0.05
MIN_DRIFTED_FEATURES = 3
KEYS = ["tr_build_id", "gh_project_name", "gh_build_started_at"]
TARGET = "is_broken"
HISTORY = ["proj_prev_broken", "proj_last5_rate", "proj_last20_rate", "proj_hist_rate"]
os.makedirs(args.output_dir, exist_ok=True)

# ---------------------------------------------------------------
# Step 1. Load the data and rebuild the history features (same logic as train.py)
# ---------------------------------------------------------------
train = pd.read_parquet(os.path.join(args.data_dir, "train.parquet"))
val = pd.read_parquet(os.path.join(args.data_dir, "validation.parquet"))
test = pd.read_parquet(os.path.join(args.data_dir, "test.parquet"))
train["split"] = "train"
val["split"] = "val"
test["split"] = "test"
all_rows = pd.concat([train, val, test])
all_rows = all_rows.sort_values(["gh_project_name", "gh_build_started_at", "tr_build_id"]).reset_index(drop=True)
past = all_rows.groupby("gh_project_name")[TARGET].shift(1)
all_rows["proj_prev_broken"] = past
all_rows["proj_last5_rate"] = past.groupby(all_rows["gh_project_name"]).transform(lambda s: s.rolling(5, min_periods=1).mean())
all_rows["proj_last20_rate"] = past.groupby(all_rows["gh_project_name"]).transform(lambda s: s.rolling(20, min_periods=1).mean())
all_rows["proj_hist_rate"] = past.groupby(all_rows["gh_project_name"]).transform(lambda s: s.expanding().mean())
all_rows[HISTORY] = all_rows[HISTORY].fillna(-1)

reference = all_rows[all_rows["split"] == "train"]
production = all_rows[all_rows["split"] != "train"].copy()
production["month"] = production["gh_build_started_at"].dt.strftime("%Y-%m")

# ---------------------------------------------------------------
# Step 2. Load the deployed model and its feature list
# ---------------------------------------------------------------
model = mlflow.pyfunc.load_model(args.model_path)
FEATURES = [spec.name for spec in model.metadata.get_input_schema().inputs]
# PSI is only meaningful for features with many values (not 0/1 flags)
numeric = [c for c in FEATURES if reference[c].nunique() > 2]


# ---------------------------------------------------------------
# Step 3. PSI: compare how a feature is spread out now vs in training
# ---------------------------------------------------------------
def psi(ref_values, cur_values, bins=10):
    edges = np.unique(np.quantile(ref_values, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(ref_values, edges)[0] / len(ref_values)
    cur_share = np.histogram(cur_values, edges)[0] / len(cur_values)
    ref_share = np.clip(ref_share, 1e-4, None)
    cur_share = np.clip(cur_share, 1e-4, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


# ---------------------------------------------------------------
# Step 4. Check every month
# ---------------------------------------------------------------
mlflow.set_experiment(args.experiment)
rows = []
with mlflow.start_run(run_name="drift_monitoring"):
    mlflow.log_params({"psi_drift_threshold": PSI_DRIFT, "max_f1_drop": MAX_F1_DROP,
                       "approved_f1": args.approved_f1, "model_path": args.model_path})
    for step, (month, batch) in enumerate(production.groupby("month")):
        scores = {c: psi(reference[c].to_numpy(), batch[c].to_numpy()) for c in numeric}
        drifted = sorted([c for c, v in scores.items() if v > PSI_DRIFT], key=lambda c: -scores[c])
        out = model.predict(batch[FEATURES])
        f1 = f1_score(batch[TARGET], out["is_broken_prediction"])
        pr_auc = average_precision_score(batch[TARGET], out["broken_probability"])
        top = max(scores, key=scores.get)
        row = {"month": month, "builds": len(batch), "broken_rate": batch[TARGET].mean(),
               "f1": f1, "pr_auc": pr_auc, "features_drifted": len(drifted),
               "max_psi": scores[top], "max_psi_feature": top, "drifted": ", ".join(drifted)}
        rows.append(row)
        mlflow.log_metrics({"f1": f1, "pr_auc": pr_auc, "broken_rate": row["broken_rate"],
                            "features_drifted": len(drifted), "max_psi": scores[top]}, step=step)
        print("%s  builds %6d  broken %.3f  F1 %.3f  PR-AUC %.3f  drifted features %d (max PSI %.2f %s)"
              % (month, len(batch), row["broken_rate"], f1, pr_auc, len(drifted), scores[top], top))

    report = pd.DataFrame(rows)
    report.to_csv(os.path.join(args.output_dir, "drift_report.csv"), index=False)

    # ---------------------------------------------------------------
    # Step 5. Decision for the latest month (the retraining trigger)
    # ---------------------------------------------------------------
    latest = report.iloc[-1]
    f1_alert = latest["f1"] < args.approved_f1 - MAX_F1_DROP
    drift_alert = latest["features_drifted"] >= MIN_DRIFTED_FEATURES
    retrain = bool(f1_alert or drift_alert)
    reasons = []
    if f1_alert:
        reasons.append("F1 %.3f is more than %.2f below the approved %.3f" % (latest["f1"], MAX_F1_DROP, args.approved_f1))
    if drift_alert:
        reasons.append("%d features drifted (PSI > %.1f): %s" % (latest["features_drifted"], PSI_DRIFT, latest["drifted"]))
    decision = {"latest_month": latest["month"], "retrain_needed": retrain, "reasons": reasons,
                "latest_f1": round(float(latest["f1"]), 3), "approved_f1": args.approved_f1}
    with open(os.path.join(args.output_dir, "monitor_decision.json"), "w") as f:
        json.dump(decision, f, indent=2)

    # ---------------------------------------------------------------
    # Step 6. Chart for the slides
    # ---------------------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    ax1.plot(report["month"], report["f1"], marker="o", color="#1f6f8b", label="F1 (monitored model)")
    ax1.axhline(args.approved_f1 - MAX_F1_DROP, color="#1f6f8b", linestyle="--", linewidth=1,
                label="F1 alert line (approved - 0.05)")
    ax1.set_ylabel("F1")
    ax1.set_ylim(0, 1)
    ax2 = ax1.twinx()
    ax2.bar(report["month"], report["features_drifted"], alpha=0.25, color="#d1495b", label="features with PSI > 0.2")
    ax2.set_ylabel("Features drifted")
    ax2.axhline(MIN_DRIFTED_FEATURES, color="#d1495b", linestyle=":", linewidth=1, label="drift alert line")
    ax1.set_title("Monitoring: model F1 and feature drift per month after training")
    ax1.tick_params(axis="x", rotation=45)
    lines = ax1.get_legend_handles_labels()
    bars = ax2.get_legend_handles_labels()
    ax1.legend(lines[0] + bars[0], lines[1] + bars[1], loc="lower left", fontsize=8)
    fig.tight_layout()
    chart = os.path.join(args.output_dir, "drift_report.png")
    fig.savefig(chart, dpi=150)

    mlflow.log_artifact(chart)
    mlflow.log_artifact(os.path.join(args.output_dir, "drift_report.csv"))
    mlflow.log_dict(decision, "monitor_decision.json")
    mlflow.set_tag("retrain_needed", str(retrain))

print("\nLatest month %s -> %s" % (decision["latest_month"], "RETRAIN NEEDED" if retrain else "HEALTHY"))
for r in reasons:
    print("  -", r)

# Let GitHub Actions read the decision
if os.environ.get("GITHUB_OUTPUT"):
    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        f.write("retrain_needed=%s\n" % str(retrain).lower())

sys.exit(1 if retrain else 0)
