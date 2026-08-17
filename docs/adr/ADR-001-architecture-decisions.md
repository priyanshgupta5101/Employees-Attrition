# Architecture Decision Records (ADR)

## ADR-001: Model Selection Strategy
**Context:** We need a classification model for attrition prediction.
**Decision:** We evaluate XGBoost, Random Forest, and Logistic Regression. We selected XGBoost as the default primary due to its strong performance on tabular data and handling of non-linear relationships.
**Trade-offs:** XGBoost is slightly less inherently interpretable than Logistic Regression.
**Consequences:** We must implement SHAP to ensure local explainability.

## ADR-002: MLflow Model Registry
**Context:** We need to track experiments, parameters, and models securely.
**Decision:** We integrate MLflow with a PostgreSQL backend.
**Trade-offs:** Adds infrastructure complexity (requires PostgreSQL and MLflow server).
**Consequences:** Allows full reproducibility and easy rollback of model versions.

## ADR-003: FastAPI Model Serving
**Context:** We need to serve the model to HR applications.
**Decision:** Use FastAPI.
**Trade-offs:** Requires engineers to adopt asynchronous Python paradigms.
**Consequences:** High performance, built-in Pydantic validation, and OpenAPI documentation out-of-the-box.

## ADR-004: Feature Pipeline Design
**Context:** We must prevent data leakage between train/test splits.
**Decision:** We strictly use Scikit-Learn `Pipeline` and `ColumnTransformer` to encapsulate all scaling, imputation, and encoding. Over-sampling (if used) is done inside the pipeline.
**Trade-offs:** Slightly more complex code than processing pandas dataframes globally.
**Consequences:** Guaranteed prevention of data leakage in production.

## ADR-005: Threshold Optimization
**Context:** The default threshold of 0.5 is inappropriate for imbalanced datasets.
**Decision:** We dynamically search for the threshold that maximizes the F1-score on the validation set during training.
**Trade-offs:** Optimizing for F1 might increase False Positives slightly compared to optimizing for Precision.
**Consequences:** The deployed model uses a custom threshold, which must be tracked in MLflow and used during inference.

## ADR-006: SHAP Explainability
**Context:** HR teams need to know *why* an employee is flagged as high-risk.
**Decision:** We use SHAP TreeExplainer.
**Trade-offs:** SHAP computation adds latency to the prediction API.
**Consequences:** The API returns top positive and negative contributing factors, greatly increasing user trust.
