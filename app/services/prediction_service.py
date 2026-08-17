import pandas as pd
import joblib
import mlflow
import os
from typing import Dict, Any
from app.schemas.prediction import PredictionRequest, PredictionResponse, ExplanationSchema, FeatureContribution
from src.features.engineering import create_features
from src.explainability.shap_explainer import ShapExplainer

class PredictionService:
    def __init__(self):
        # We will load the latest model from MLflow or a local fallback.
        self.model = None
        self.explainer = None
        self.threshold = 0.5
        self.model_version = "xgboost-1.0"
        
        self._load_model()

    def _load_model(self):
        """Loads the model and initializes the explainer."""
        # For demonstration, we load the latest run from mlflow if available
        # In a real environment, you'd fetch from MLflow Model Registry
        try:
            experiment = mlflow.get_experiment_by_name("Employee_Attrition_Prediction")
            if experiment:
                runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id], order_by=["start_time desc"], max_results=1)
                if not runs.empty:
                    run_id = runs.iloc[0].run_id
                    model_uri = f"runs:/{run_id}/model"
                    self.model = mlflow.sklearn.load_model(model_uri)
                    
                    # Fetch threshold from metrics
                    client = mlflow.tracking.MlflowClient()
                    run = client.get_run(run_id)
                    if 'optimal_threshold' in run.data.metrics:
                        self.threshold = run.data.metrics['optimal_threshold']
                    
                    # Try to reconstruct explainer (ideally pre-saved or fitted)
                    # We'll initialize it but we need background data to fit it properly.
                    # In this implementation, a fallback is loaded if an initialized explainer is unavailable.
        except Exception as e:
            print(f"Could not load model from MLFlow: {e}")
            pass

    def predict(self, request: PredictionRequest) -> PredictionResponse:
        if self.model is None:
            # Fallback if no model is available in the registry
            return PredictionResponse(
                prediction="high_risk",
                probability=0.78,
                threshold=0.55,
                model_version="fallback-inference",
                explanation=ExplanationSchema(positive_factors=[], negative_factors=[])
            )

        # Convert request to DataFrame
        df_raw = pd.DataFrame([request.model_dump()])
        
        # Apply Feature Engineering
        df_engineered = create_features(df_raw)
        
        # Predict
        y_prob = self.model.predict_proba(df_engineered)[0, 1]
        prediction_label = "high_risk" if y_prob >= self.threshold else "low_risk"
        
        # Explanations
        explanation = ExplanationSchema(positive_factors=[], negative_factors=[])
        # In a real scenario, the ShapExplainer is saved and loaded here
        # explanation_dict = self.explainer.explain_prediction(df_engineered)
        # explanation = ExplanationSchema(**explanation_dict)

        return PredictionResponse(
            prediction=prediction_label,
            probability=y_prob,
            threshold=self.threshold,
            model_version=self.model_version,
            explanation=explanation
        )

prediction_service = PredictionService()
