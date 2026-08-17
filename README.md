# Employee Attrition Prediction & Explainability Platform

![Python](https://img.shields.io/badge/python-3.13-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688.svg?logo=fastapi)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0.3-blue.svg)
![MLflow](https://img.shields.io/badge/MLflow-2.11.3-blue.svg)
![Docker](https://img.shields.io/badge/Docker-Enabled-2496ED.svg?logo=docker)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## Overview
The Employee Attrition Prediction & Explainability Platform provides an ML system for estimating employee attrition risk from structured workforce data. The platform implements reproducible training, model evaluation, versioned inference, SHAP-based explanations, fairness analysis, and drift monitoring.

## Architecture
The system handles synchronous prediction requests while model training and evaluation execute as separate offline workflows. Stateless API instances can be scaled horizontally. Model artifacts and hyperparameters are loaded dynamically from a PostgreSQL-backed MLflow registry.

```mermaid
graph TD
    subgraph "Client Layer"
        C[HR Application]
    end

    subgraph "Prediction Service (FastAPI)"
        API[API Routes]
        Val[Pydantic Validation]
        Pred[Inference Engine]
        Expl[SHAP Explainer]
    end

    subgraph "MLOps Infrastructure"
        MLF[MLflow Server]
        DB[(PostgreSQL)]
    end

    subgraph "Observability"
        Prom[Prometheus]
        Graf[Grafana]
    end

    C -->|POST /api/v1/predict| API
    API --> Val
    Val --> Pred
    Pred --> Expl
    Pred -.->|Load Artifacts| MLF
    MLF -.->|Store Metadata| DB
    API -.->|Expose /metrics| Prom
    Prom --> Graf
```

## Data Pipeline
Raw datasets undergo rigorous validation against predefined Pydantic schemas prior to preprocessing. This ensures constraints (e.g., bounds checking on age, strict categorical definitions) are met, preventing silent data corruption from propagating downstream.

## Feature Engineering
Domain-specific features are constructed to capture relative employment metrics:
- `Income_to_Age_Ratio`: Normalizes compensation against employee age.
- `Tenure_to_Age_Ratio`: Normalizes company tenure against age.
- `Satisfaction_Aggregate`: Computes mean satisfaction across environment, job, and relationship dimensions.
- `Promotion_Gap`: Normalizes the time since last promotion relative to overall company tenure.

## Model Training
The training workflow utilizes an automated pipeline executing randomized hyperparameter optimization over multiple candidate models, defaulting to XGBoost due to its handling of non-linear relationships. Class imbalance is addressed via sample weighting within the objective function, explicitly avoiding synthetic oversampling methods (e.g., SMOTE) that risk data leakage prior to validation splits.

```mermaid
flowchart LR
    A[(Raw Data)] --> B[Validation]
    B --> C[Feature Engineering]
    C --> D{Train/Test Split}
    D -->|Train| E[Sklearn Pipeline]
    D -->|Test| F[Evaluation]
    E --> G[XGBoost Classifier]
    G --> F
    F --> I[Threshold Optimization]
    I --> J[SHAP Explainer]
    G -.-> K[(MLflow Registry)]
    I -.-> K
    J -.-> K
```

## Evaluation
Accuracy is discarded as an evaluation metric due to class imbalance. Candidate models are evaluated using F1-Score, PR-AUC, ROC-AUC, and the Brier Score for probability calibration. The classification threshold is optimized dynamically against the validation set to maximize F1, rather than defaulting to `0.5`.

## Explainability
SHAP (SHapley Additive exPlanations) values are computed to expose feature contributions for individual predictions. The API returns the top positive and negative contributing factors for every inference request, supplying mathematical attribution to the model's output.

## Model Registry
MLflow stores experiment metadata, hyperparameter configurations, evaluation metrics, and serialized model artifacts. PostgreSQL serves as the authoritative backend store for MLflow tracking, ensuring reproducible lineage for all deployed artifacts.

## Inference API
The prediction API is implemented with FastAPI and exposes versioned endpoints. The service validates incoming payloads, executes the preprocessor transformations, and returns a calibrated probability along with the optimized classification threshold and SHAP explanations.

## Monitoring
Prometheus scrapes the API's `/metrics` endpoint to track system telemetry, including request latency (p50, p95, p99), HTTP error rates, and prediction distributions. Grafana dashboards visualize these metrics for operational oversight.

## Drift Detection
Feature distributions and prediction outputs are logged for offline comparative analysis against the original training baselines to detect statistical drift and signal the necessity for model retraining.

## Responsible Use
This system is strictly designed for decision-support. It does not automate employment decisions. Human decision-makers retain complete responsibility for interpreting the Attrition Risk Score, Probability, and Model Explanations. The model's performance is periodically evaluated across available demographic subgroups to monitor for unintended performance disparities.

## Testing
The repository employs `pytest` for unit and integration testing. Tests validate the integrity of the Pydantic schemas, feature engineering logic, and FastAPI endpoints. 

## Deployment
The platform is containerized using Docker and orchestrated via Docker Compose. The deployment topology encapsulates the FastAPI application, PostgreSQL database, MLflow server, Prometheus, and Grafana instances into isolated networks.
```bash
make docker-up
```

## Configuration
Application secrets, database credentials, and internal service URIs are configured via environment variables and parsed via Pydantic settings. 

| Environment Variable | Description | Default Value |
|----------------------|-------------|---------------|
| `MLFLOW_TRACKING_URI`| URI for the MLflow tracking server | `http://mlflow:5000` |
| `POSTGRES_USER`      | Database username for MLflow | `postgres` |
| `POSTGRES_PASSWORD`  | Database password for MLflow | `postgres` |
| `POSTGRES_DB`        | Database name for MLflow metadata | `mlflow` |
| `GF_SECURITY_ADMIN_PASSWORD` | Grafana admin password | `admin` |

## Development
To execute the pipeline locally:
```bash
make install
make train
make test
```

## Architecture Decisions
Architectural decisions are documented as ADRs. See [ADR-001-architecture-decisions.md](docs/adr/ADR-001-architecture-decisions.md) for rationale regarding model selection, pipeline design, and explainability strategies.

## Limitations
Current evaluation utilizes the provided historical dataset. Additional validation and rigorous fairness audits are required before applying the model to different geographic or organizational populations. The repository does not include enterprise identity management, single sign-on (SSO), or privacy compliance controls.

## Future Work
- Integration of a distributed message broker (e.g., Kafka) for asynchronous prediction logging.
- Implementation of an automated continuous integration pipeline targeting drift detection thresholds.
