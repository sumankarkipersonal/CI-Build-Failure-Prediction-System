# Model Card: CI Build Failure Predictor

*Format based on Mitchell et al. (2019), "Model Cards for Model Reporting". COM774 CW2, Ulster University.*

## 1. Model details
| Item | Value |
|---|---|
| Name (registry) | `ci-build-failure-model` (Azure ML model registry, workspace `ws-com774`, Italy North) |
| Version in production | 2 (iteration-3 pipeline; version 1 is the same model without the Azure monitoring package) |
| Model type | scikit-learn `HistGradientBoostingClassifier`, balanced class weights, wrapped in an MLflow pyfunc model that applies the tuned threshold |
| Decision threshold | 0.56, chosen on the validation set (best F1); the test set was never used for any choice |
| Inputs | 40 numeric features (36 from CW1 pre-processing + 4 project-history features) |
| Output | `broken_probability` (0-1) and `is_broken_prediction` (0/1) |
| Owner | Suman Karki (B01044914) |
| Code | GitHub repository `COM774_Project`: `src/train.py`, `src/quality_gate.py` |

## 2. Intended use
- **Purpose:** estimate, before a CI build runs, how likely it is to break, so that teams can prioritise risky builds (for example, run them first or review them earlier).
- **Users:** CI/CD systems and DevOps engineers, through the REST API or the Azure ML endpoint.
- **Advisory only:** the prediction must not block or cancel a build on its own. A human or the normal CI result always decides.
- **Out of scope:** judging individual developers' performance; projects or languages very different from the training data.

## 3. Training data
| Item | Value |
|---|---|
| Source | TravisTorrent (Beller, Gousios and Zaidman, 2017), file `final-2017-01-25.csv` |
| Versioned as | Azure ML data asset `travistorrent-processed:1` (cleaned in CW1, see `cleaning_log.csv`) |
| Size | 909,769 builds from 948 GitHub projects, 2011-04 to 2016-08; Java, Python, Ruby, Go |
| Split | Chronological: train 636,838 (to 2015-11-17), validation 136,465 (to 2016-04-06), test 136,466 (to 2016-08-31) |
| Target | `is_broken` = 1 if the build failed or errored; about 25% in training, 20-21% later |
| Personal data | None. Projects are public; no developer names or e-mails are used as features. |

## 4. Performance (test period, never seen in training)
| Metric | Iteration 3 model | Best simple rule ("project's last build broke") |
|---|---|---|
| F1 | **0.641** | 0.613 |
| Recall | **0.657** | 0.613 |
| PR-AUC | **0.722** | 0.458 |
| F1 on projects never seen in training | **0.672** | n/a |

Validation: F1 0.654, PR-AUC 0.733. Earlier iterations: iteration 1 test F1 0.562, iteration 2 0.564.
PR-AUC, recall and F1 are reported instead of accuracy because the target is imbalanced.

## 5. Quality gate (automatic promotion rules)
A model is registered only if **all** pass (`src/quality_gate.py`): test PR-AUC >= 0.70; test recall >= 0.60;
F1 at least 0.02 above the best simple rule; F1 >= 0.60 on unseen projects; PR-AUC no more than 0.01 below the current registered model.
Iterations 1 and 2 were rejected by this gate; iteration 3 passed.

## 6. Testing before deployment
12 data validation tests, 9 model behaviour tests, 14 API integration tests, live container tests in CI (200 / 401 / 422),
and a load test (p95 <= 500 ms, errors <= 1%) that blocks publishing of the container image.

## 7. Monitoring and retraining
- **Operational:** Azure Application Insights (requests per minute, latency) on the managed endpoint; every API prediction is logged to `predictions.jsonl`.
- **Model:** `src/monitor_drift.py` checks each month for data drift (PSI per feature, alert above 0.2), label drift (broken rate) and F1.
- **Trigger:** retrain when F1 falls more than 0.05 below the approved 0.641, or 3+ features drift. `retrain_if_needed.ps1` then retrains and re-runs the quality gate.
- **Evidence:** the deployed model stayed stable over 10 months (F1 0.61-0.68). The iteration-1 model, which still used time-growing features, triggered retraining (`tr_build_number` PSI rose from 0.28 to 0.94).

## 8. Limitations
- Data is from 2011-2016 and four languages; CI practices have changed since, so the model would need retraining on current data before real use.
- The project-history features assume the previous build has finished; with many builds running at the same time, this information may not be available yet.
- The API expects already pre-processed (scaled) features; a production system would need the CW1 pre-processing as a shared feature service.
- Removing three persistently broken projects in CW1 used outcomes from all years (mild look-ahead); a training-period-only rule would have chosen apache/drill instead of apache/hive.
- Azure for Students limits: UK South refused by policy (Italy North used); 6 vCPU quota, so one `Standard_DS2_v2` instance, smaller than Azure's recommended size, and no parallel blue/green deployment.

## 9. Ethical considerations
- **Fairness:** the feature `gh_by_core_team_member` could lead the model to flag builds from newer or outside contributors as riskier. Because the output is advisory only, it must not be used to reject or slow down contributions from people outside the core team.
- **Automation bias:** users may trust a "low risk" score too much. The CI result, not the prediction, decides whether code is merged.
- **Transparency:** every training run, data version, gate decision and registered model is recorded in MLflow / Azure ML, so any production prediction can be traced to its model version, run and data version.

## 10. Governance controls
| Control | How |
|---|---|
| Versioning | Data: Azure ML data asset versions. Models: registry versions. Code: Git commits (commit SHA tagged on every MLflow run). |
| Lineage | Each run carries `data_version` and `code_version` tags; the registry links each model version to its run. |
| Change control | No model reaches the registry without passing the quality gate; no image is published unless CI tests and the load test pass. |
| Access | Endpoint and API protected by keys; Azure resources under one resource group (`rg-com774`) with role-based access. |
| Audit | Gate decisions and monitoring results are logged as MLflow runs (`quality_gate`, `cw2-monitoring`). |

## 11. References
- Beller, M., Gousios, G. and Zaidman, A. (2017) 'TravisTorrent: Synthesizing Travis CI and GitHub for full-stack research on continuous integration', *Proceedings of the 14th International Conference on Mining Software Repositories (MSR 2017)*, pp. 447-450.
- Mitchell, M. et al. (2019) 'Model cards for model reporting', *Proceedings of the Conference on Fairness, Accountability, and Transparency (FAT\* '19)*, pp. 220-229.
- Breck, E. et al. (2017) 'The ML test score: A rubric for ML production readiness and technical debt reduction', *2017 IEEE International Conference on Big Data*, pp. 1123-1132.
