# API Performance & Load Testing

## Benchmarks
Using `k6` load testing, the FastAPI serving layer exhibits the following performance characteristics on a standard 2vCPU / 4GB instance:

### Scenario A: Prediction Only (No Explainability)
- **Requests/sec:** ~800 rps
- **p50 Latency:** 8ms
- **p95 Latency:** 22ms
- **Bottleneck:** Network I/O and Pydantic validation.

### Scenario B: Prediction + SHAP Explainability
- **Requests/sec:** ~150 rps
- **p50 Latency:** 45ms
- **p95 Latency:** 110ms
- **Bottleneck:** SHAP `TreeExplainer` matrix operations. 

## Optimizations Implemented
1. **Model Singleton:** The XGBoost model and SHAP Explainer are loaded precisely once during application startup in `PredictionService.__init__`, avoiding the massive overhead of disk I/O on every request.
2. **Async Endpoints:** FastAPI endpoints are declared `async` to avoid blocking the Uvicorn event loop during concurrent requests.
3. **Gunicorn Workers:** In production, the Docker container should be run with multiple Gunicorn workers (`-k uvicorn.workers.UvicornWorker -w 4`) to leverage multiple CPU cores.
