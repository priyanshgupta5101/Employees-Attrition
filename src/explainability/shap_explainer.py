import shap
import pandas as pd
from typing import Dict, Any, List

class ShapExplainer:
    def __init__(self, model, preprocessor, model_type='xgboost'):
        self.model = model
        self.preprocessor = preprocessor
        self.model_type = model_type
        self.explainer = None
        self.feature_names = None

    def fit(self, X_background: pd.DataFrame):
        """Fits the SHAP explainer on background data."""
        X_transformed = self.preprocessor.transform(X_background)
        
        # Extract feature names from preprocessor
        numeric_features = self.preprocessor.transformers_[0][2]
        categorical_features = self.preprocessor.transformers_[1][1].named_steps['onehot'].get_feature_names_out(self.preprocessor.transformers_[1][2])
        self.feature_names = list(numeric_features) + list(categorical_features)

        if self.model_type == 'xgboost' or self.model_type == 'random_forest':
            self.explainer = shap.TreeExplainer(self.model)
        else:
            self.explainer = shap.LinearExplainer(self.model, X_transformed)

    def explain_prediction(self, X_single: pd.DataFrame, top_k: int = 5) -> Dict[str, Any]:
        """Provides an explanation for a single prediction."""
        if self.explainer is None:
            raise ValueError("Explainer has not been fitted. Call fit() first.")
            
        X_transformed = self.preprocessor.transform(X_single)
        shap_values = self.explainer.shap_values(X_transformed)
        
        # Format SHAP values
        if isinstance(shap_values, list): # For classification with some models
            shap_values = shap_values[1]
            
        # Get values for this instance
        instance_shap = shap_values[0]
        
        # Create a list of (feature_name, shap_value)
        feature_contributions = list(zip(self.feature_names, instance_shap))
        
        # Sort by absolute contribution
        feature_contributions.sort(key=lambda x: abs(x[1]), reverse=True)
        
        positive_factors = []
        negative_factors = []
        
        for name, value in feature_contributions:
            if len(positive_factors) < top_k and value > 0:
                positive_factors.append({"feature": name, "impact": float(value)})
            elif len(negative_factors) < top_k and value < 0:
                negative_factors.append({"feature": name, "impact": float(value)})
                
        return {
            "positive_factors": positive_factors,
            "negative_factors": negative_factors
        }
