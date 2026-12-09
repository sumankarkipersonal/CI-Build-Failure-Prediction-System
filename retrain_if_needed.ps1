# retrain_if_needed.ps1  -  COM774 CW2: the monitoring -> retraining -> quality gate loop
#
# 1. Monitor the model (data drift + performance per month)
# 2. Only if monitoring says RETRAIN NEEDED: retrain with the iteration-3 pipeline
# 3. Pass the new model through the same quality gate before it can be registered
#
# Run (PowerShell, project folder, .venv311 active):
#   powershell -ExecutionPolicy Bypass -File retrain_if_needed.ps1
#   powershell -ExecutionPolicy Bypass -File retrain_if_needed.ps1 -ModelPath "runs:/<run_id>/model" -ApprovedF1 0.502
# In production this loop would run on a schedule (an Azure ML pipeline schedule or a
# scheduled GitHub Actions workflow) instead of by hand.

param(
    [string]$ModelPath = "app/model",
    [double]$ApprovedF1 = 0.641
)

Write-Host "===== 1. Monitoring: $ModelPath ====="
python src/monitor_drift.py --model_path $ModelPath --approved_f1 $ApprovedF1
if ($LASTEXITCODE -eq 0) {
    Write-Host "Model healthy - no retraining needed."
    exit 0
}
if ($LASTEXITCODE -ne 1) {
    Write-Host "Monitoring did not run correctly - stopping."
    exit 2
}

Write-Host "===== 2. Retraining (iteration-3 pipeline) ====="
python src/train.py --iteration 3
if ($LASTEXITCODE -ne 0) {
    Write-Host "Training failed - stopping."
    exit 2
}

Write-Host "===== 3. Quality gate ====="
python src/quality_gate.py --iteration 3
if ($LASTEXITCODE -eq 0) {
    Write-Host "Retrained model passed the gate and was registered. Next: deploy the new version."
} else {
    Write-Host "Retrained model was rejected by the gate - the current model stays in production."
}
