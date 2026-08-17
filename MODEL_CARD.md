# Model Card: Employee Attrition Prediction

## Model Purpose
The primary purpose of this model is to predict the likelihood of voluntary employee attrition, providing actionable insights for HR and management. The model helps organizations proactively identify retention risks and understand the driving factors behind them.

## Intended Use
This model is intended strictly for **decision support and workforce analytics**. It is designed to flag employees who might be at high risk of leaving, allowing HR to intervene with retention strategies (e.g., career growth discussions, compensation reviews, work-life balance adjustments).

## Out-of-Scope Use
**This is NOT an automated employment decision system.**
The model MUST NOT be used to:
- Automatically terminate employees.
- Reject candidates during hiring.
- Deny promotions or compensation increases.
- Make disciplinary decisions.
- Make any decision that significantly impacts an individual's employment status without human oversight.

## Training Data
The model is trained on a structured HR dataset (such as the IBM HR Analytics Employee Attrition & Performance dataset). It contains features related to demographics, job roles, satisfaction levels, compensation, and tenure.

## Features
Key features include:
- `Income_to_Age_Ratio`
- `Tenure_to_Age_Ratio`
- `JobSatisfaction`
- `EnvironmentSatisfaction`
- `OverTime`
- `DistanceFromHome`

## Evaluation
The model is evaluated using metrics that prioritize the real-world cost of misclassification:
- **Primary Metric:** F1-Score (balances Precision and Recall).
- **Secondary Metrics:** ROC-AUC, Brier Score (for probability calibration), Precision, and Recall.
Accuracy is not used as a primary metric due to the inherent class imbalance in attrition datasets.

## Known Limitations
- The model relies heavily on self-reported satisfaction metrics, which may be biased or noisy.
- It does not account for external macroeconomic factors or highly personal life events.

## Fairness Analysis
The model's performance should be regularly audited across different demographic groups (e.g., Gender, Age). A dedicated `RESPONSIBLE_AI.md` document tracks the fairness evaluation and proxy variables.

## Explainability
Every prediction is accompanied by a SHAP (SHapley Additive exPlanations) summary, indicating the top features driving the prediction. These explanations are mathematical attributions, not causal claims.

## Human Oversight
All model outputs require interpretation by trained HR professionals. The model provides a risk score, but the context of the employee's situation must be assessed by a human.
