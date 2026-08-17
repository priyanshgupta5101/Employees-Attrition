# Operations Runbook

## Incident: API Unavailable
**Symptoms:** Requests to `/api/v1/predict` timeout or return 5xx errors.
**Diagnosis:** Check if the FastAPI Docker container is running. Check Prometheus `/metrics` for scrape failures.
**Recovery:** Restart the `api` service (`docker compose restart api`).
**Prevention:** Ensure adequate memory limits and replicas.

## Incident: High Prediction Latency
**Symptoms:** p95 latency exceeds 500ms.
**Diagnosis:** SHAP explanation computation might be blocking the event loop, or the model is being reloaded per request.
**Recovery:** Verify that `PredictionService` loads the model *once* during initialization.
**Prevention:** Profile SHAP computation. If too slow, consider running it asynchronously or pre-computing baselines.

## Incident: Data Drift Detected
**Symptoms:** Grafana dashboard shows feature distributions deviating significantly from the training baseline (e.g., Average `JobSatisfaction` drops).
**Diagnosis:** Run the offline drift detection script.
**Recovery:** This does not require immediate API rollback unless prediction accuracy is affected. Schedule a retraining pipeline run.
**Prevention:** Maintain strict Pydantic validation to block malformed data at the API edge.

## Incident: Bad Model Deployment
**Symptoms:** Prediction error rate spikes, or all predictions return the exact same probability.
**Diagnosis:** Check MLflow for the currently promoted model version.
**Recovery:** Rollback to the previous version using MLflow Model Registry tags, then restart the API.
**Prevention:** Enforce stricter regression tests in the CI/CD pipeline before promoting models.
