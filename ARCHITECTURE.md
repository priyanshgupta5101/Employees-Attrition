# Architecture

This document describes the high-level architecture of the Employee Attrition ML Platform.

## System Architecture

```mermaid
graph TD
    User([HR / Analytics User]) -->|HTTP POST| API[FastAPI Service]
    
    subgraph "Prediction Service (FastAPI)"
        API --> Auth[Auth & Rate Limiting]
        Auth --> Val[Pydantic Validation]
        Val --> Pred[Prediction Engine]
        Val --> Expl[SHAP Explainer]
    end
    
    subgraph "Model Service"
        Pred --> Registry[MLflow Model Registry]
        Registry --> PostgreSQL[(PostgreSQL Audit/Metadata)]
    end
    
    subgraph "Observability"
        API --> Metrics[Prometheus]
        Metrics --> Dash[Grafana Dashboard]
    end
```

## Components

### 1. Data Pipeline
The data pipeline runs strictly offline via CLI (`python -m src.pipelines.training_pipeline`). It performs Pydantic validation on raw CSV inputs, eliminating invalid rows before they pollute training. A scikit-learn `ColumnTransformer` is used to build preprocessing steps (Scaling, Imputation, One-Hot Encoding) ensuring no data leakage between train/test splits.

### 2. Model Training & Registry (MLflow)
The training pipeline executes randomized hyperparameter search across multiple candidate algorithms (XGBoost, Random Forest, Logistic Regression). 
All runs, parameters, and metrics are tracked via MLflow. The best-performing model (optimized for F1-Score via dynamic thresholding) is logged alongside its serialized SHAP explainer.

### 3. FastAPI Serving
The prediction API is built with FastAPI for asynchronous, high-throughput processing. It accepts employee profiles, validates them against the `PredictionRequest` schema, processes features, and returns a rich JSON response containing the prediction, calibrated probability, and SHAP-based local explanations.

### 4. Observability & Drift Detection
The API exposes a `/metrics` endpoint scraped by Prometheus. This tracks system latency, prediction distributions, and request counts. In production, this data feeds into Grafana to monitor prediction drift over time.
