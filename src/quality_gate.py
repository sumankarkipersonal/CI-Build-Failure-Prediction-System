"""
quality_gate.py  -  COM774 CW2: automatic promotion gate

Reads outputs/summary_iterN.json (written by train.py), picks the best model of that
iteration, runs five checks, and only if ALL pass registers the model in the MLflow
Model Registry as the new production candidate.

The exit code is what makes it automatic:
  exit 0 = PASSED  -> GitHub Actions carries on to build and deploy
  exit 1 = FAILED  -> GitHub Actions stops, nothing is deployed

How to run
  python src/quality_gate.py --iteration 3
"""

import argparse
import json
import os
import sys

import mlflow
from mlflow.tracking import MlflowClient

# ---------------------------------------------------------------
# Step 1. The gate thresholds (each one is justified for the slides)
# ---------------------------------------------------------------
MIN_TEST_PR_AUC = 0.70        # ranking quality on an imbalanced target (25% broken); accuracy would mislead
MIN_TEST_RECALL = 0.60        # the model must catch most broken builds, the costly case for developers
MIN_F1_GAIN_OVER_RULE = 0.02  # must beat the best simple rule by a margin, otherwise the rule is enough
MIN_NEW_PROJECT_F1 = 0.60     # must still work on projects never seen in training
MAX_DROP_VS_CHAMPION = 0.01   # regression test: PR-AUC may not fall more than 0.01 below the current model

MODEL_NAME = "ci-build-failure-model"

parser = argparse.ArgumentParser()
parser.add_argument("--iteration", type=int, required=True)
parser.add_argument("--output_dir", default="outputs")
parser.add_argument("--experiment", default="cw2-ci-build-failure")
args = parser.parse_args()

# ---------------------------------------------------------------
# Step 2. Read the results written by train.py
# ---------------------------------------------------------------
summary_path = os.path.join(args.output_dir, "summary_iter%d.json" % args.iteration)
with open(summary_path) as f:
    summary = json.load(f)

models = [r for r in summary["results"] if not r["model"].startswith("naive")]
rules = [r for r in summary["results"] if r["model"].startswith("naive")]

# Choose the candidate on VALIDATION PR-AUC. The test set is only used to check it.
candidate = models[0]
for r in models:
    if r["val_pr_auc"] > candidate["val_pr_auc"]:
        candidate = r

best_rule = rules[0]
for r in rules:
    if r["test_f1"] > best_rule["test_f1"]:
        best_rule = r

print("Iteration %d candidate: %s (run %s, threshold %.2f)"
      % (args.iteration, candidate["model"], candidate["run_id"], candidate["threshold"]))

# ---------------------------------------------------------------
# Step 3. Find the current champion (latest registered model version), if any
# ---------------------------------------------------------------
client = MlflowClient()
champion_pr_auc = None
champion_version = None
try:
    versions = client.search_model_versions("name='%s'" % MODEL_NAME)
    if versions:
        latest = versions[0]
        for v in versions:
            if int(v.version) > int(latest.version):
                latest = v
        champion_version = latest.version
        champion_pr_auc = client.get_run(latest.run_id).data.metrics["test_pr_auc"]
except Exception as e:
    print("No champion found yet (%s)" % type(e).__name__)

# ---------------------------------------------------------------
# Step 4. The five checks
# ---------------------------------------------------------------
checks = []
checks.append(("test PR-AUC >= %.2f" % MIN_TEST_PR_AUC,
               candidate["test_pr_auc"], candidate["test_pr_auc"] >= MIN_TEST_PR_AUC))
checks.append(("test recall >= %.2f" % MIN_TEST_RECALL,
               candidate["test_recall"], candidate["test_recall"] >= MIN_TEST_RECALL))
needed_f1 = best_rule["test_f1"] + MIN_F1_GAIN_OVER_RULE
checks.append(("test F1 >= best rule (%s %.3f) + %.2f" % (best_rule["model"], best_rule["test_f1"], MIN_F1_GAIN_OVER_RULE),
               candidate["test_f1"], candidate["test_f1"] >= needed_f1))
new_f1 = candidate.get("test_newproj_f1", 0.0)
checks.append(("unseen-project F1 >= %.2f" % MIN_NEW_PROJECT_F1,
               new_f1, new_f1 >= MIN_NEW_PROJECT_F1))
if champion_pr_auc is None:
    checks.append(("no regression vs champion (no champion yet)", candidate["test_pr_auc"], True))
else:
    checks.append(("no regression vs champion v%s (PR-AUC %.3f)" % (champion_version, champion_pr_auc),
                   candidate["test_pr_auc"], candidate["test_pr_auc"] >= champion_pr_auc - MAX_DROP_VS_CHAMPION))

print()
for name, value, ok in checks:
    print("  [%s] %-60s value %.3f" % ("PASS" if ok else "FAIL", name, value))

passed = all(ok for _, _, ok in checks)
print("\nGATE RESULT:", "PASSED" if passed else "FAILED")

# ---------------------------------------------------------------
# Step 5. Record the decision in MLflow (governance: every decision is logged)
# ---------------------------------------------------------------
mlflow.set_experiment(args.experiment)
with mlflow.start_run(run_name="iter%d_quality_gate" % args.iteration):
    mlflow.set_tags({"iteration": args.iteration, "model_type": "quality_gate",
                     "candidate_run_id": candidate["run_id"], "candidate_model": candidate["model"],
                     "gate_result": "passed" if passed else "failed"})
    mlflow.log_metrics({"gate_passed": int(passed),
                        "checks_passed": sum(1 for _, _, ok in checks if ok),
                        "candidate_test_pr_auc": candidate["test_pr_auc"],
                        "candidate_test_f1": candidate["test_f1"]})
    mlflow.log_dict({"checks": [{"check": n, "value": v, "passed": ok} for n, v, ok in checks]},
                    "gate_checks.json")

# ---------------------------------------------------------------
# Step 6. Promote (register) only if every check passed
# ---------------------------------------------------------------
decision = {"iteration": args.iteration, "passed": passed, "candidate": candidate["model"],
            "run_id": candidate["run_id"], "threshold": candidate["threshold"],
            "checks": [{"check": n, "value": v, "passed": ok} for n, v, ok in checks]}

if passed:
    result = mlflow.register_model("runs:/%s/model" % candidate["run_id"], MODEL_NAME)
    decision["registered_version"] = result.version
    print("Registered %s version %s" % (MODEL_NAME, result.version))

with open(os.path.join(args.output_dir, "gate_decision.json"), "w") as f:
    json.dump(decision, f, indent=2)

if not passed:
    sys.exit(1)
