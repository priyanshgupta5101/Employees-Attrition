# Responsible AI & Fairness Analysis

## Intended Use
This platform is designed to assist HR teams in identifying potential attrition risks to improve employee retention and well-being. It is a **decision-support tool** only.

## Human Oversight
Human judgment is mandatory. No automated actions (e.g., firing, demotion, or automated emails regarding employment status) should ever be triggered directly from the model's prediction. The prediction serves as a signal to initiate a conversation or review.

## Out-of-Scope Use
- Automated hiring or firing.
- Performance management automation.
- Disciplinary tracking.

## Fairness Evaluation
When evaluating the model, we measure False Positive Rates (FPR) and False Negative Rates (FNR) across available demographic groups (e.g., Gender). 
- If the model systematically predicts higher attrition risk for a specific protected group due to proxy variables, it must be flagged for retraining or feature redaction.
- We do not claim the model is completely "fair." Fairness in ML is contextual. We actively monitor for disparities in Recall and FPR.

## Proxy Variables
Variables such as `JobRole`, `Department`, or `EducationField` can sometimes act as proxies for protected classes (e.g., gender or race). We monitor the SHAP feature importance of these variables to ensure they do not dominate the prediction unethically.

## Bias & Explainability Limitations
SHAP values provide mathematical attribution (how much a feature shifted the prediction from the base value). **They do not provide causal evidence.** 
For example, if `OverTime` has a high positive SHAP value, it means the model associates overtime with higher attrition risk. It does not definitively prove that stopping overtime will prevent the employee from leaving.

## Privacy Considerations
Predictions and features are processed ephemerally or stored securely in a PostgreSQL audit log with strict access controls. Employee identifying information (e.g., Names, SSNs) should not be passed to the model API.

## Model Retirement
If the model exhibits significant, unmitigable bias or its F1-Score degrades below the documented baseline (e.g., due to a major shift in company culture or remote work policies), it will be retired and replaced by a simpler rules-based heuristic until a new model is approved.
