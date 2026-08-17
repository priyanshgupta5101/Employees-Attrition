# Model Evaluation Strategy

## Core Metrics
In the context of Employee Attrition, classifying the majority class ("No Attrition") accurately is trivial, but classifying the minority class ("Attrition") is crucial.
Thus, **Accuracy is an invalid metric**.

We evaluate candidate models using:
1. **F1-Score (Primary):** The harmonic mean of Precision and Recall. Maximizes the balance between False Positives (HR intervenes unnecessarily) and False Negatives (HR misses a quitting employee).
2. **ROC-AUC:** Evaluates the model's ability to rank employees by risk score correctly, regardless of the chosen threshold.
3. **Brier Score:** Evaluates the calibration of the predicted probabilities. A well-calibrated probability of 0.8 means that 80% of employees with that score actually leave.

## Threshold Optimization
Instead of relying on the default `0.5` decision threshold, we iterate through thresholds `[0.1, 0.9]` on the validation set to find the value that maximizes the F1-Score. This optimized threshold is logged alongside the model in MLflow and utilized during FastAPI inference.

## Regression Checks
Before a model is promoted to production, it must pass a baseline regression suite on a holdout test set:
- F1-Score >= 0.40
- ROC-AUC >= 0.70
Models failing these checks are rejected, preventing degraded models from reaching HR users.
