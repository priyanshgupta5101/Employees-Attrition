import os
import argparse
import mlflow
import mlflow.sklearn
from datetime import datetime

from src.data.validation import load_data
from src.features.engineering import create_features, separate_features_target
from src.data.preprocessing import split_data, create_preprocessor
from src.models.train import build_model_pipeline, hyperparameter_optimization
from src.models.evaluate import evaluate_model, optimize_threshold
from src.explainability.shap_explainer import ShapExplainer

import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_pipeline(data_path: str, model_type: str = 'xgboost'):
    logger.info("Loading and validating dataset...")
    df = load_data(data_path)
    
    logger.info("Performing feature engineering...")
    df_engineered = create_features(df)
    
    logger.info("Preprocessing and splitting data...")
    X, y = separate_features_target(df_engineered)
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    preprocessor = create_preprocessor(X_train)
    
    # MLflow tracking
    mlflow.set_experiment("Employee_Attrition_Prediction")
    with mlflow.start_run():
        logger.info(f"Training {model_type} model...")
        pipeline = build_model_pipeline(preprocessor, model_type)
        
        best_model, best_params = hyperparameter_optimization(pipeline, X_train, y_train, model_type)
        
        mlflow.log_params(best_params)
        mlflow.log_param("model_type", model_type)
        
        logger.info("Evaluating model...")
        # Get probabilities
        y_prob = best_model.predict_proba(X_test)[:, 1]
        
        # Optimize threshold
        best_thresh = optimize_threshold(y_test, y_prob)
        mlflow.log_metric("optimal_threshold", best_thresh)
        logger.info(f"Optimal Threshold: {best_thresh}")
        
        metrics = evaluate_model(y_test, y_prob, threshold=best_thresh)
        for k, v in metrics.items():
            mlflow.log_metric(k, v)
        logger.info(f"Metrics: {metrics}")
        
        logger.info("Saving Model & Explainer...")
        mlflow.sklearn.log_model(best_model, "model")
        
        logger.info("Generating Model Signature and Example Explanations...")
        explainer = ShapExplainer(best_model.named_steps['classifier'], preprocessor, model_type)
        explainer.fit(X_train)
        
        example_explanation = explainer.explain_prediction(X_test.iloc[[0]])
        logger.info(f"Example Explanation: {example_explanation}")
        
        logger.info("Pipeline Complete. Run 'mlflow ui' to view results.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="data/raw/EmployeeAttrition.csv")
    parser.add_argument("--model_type", type=str, default="xgboost", choices=['xgboost', 'random_forest', 'logistic_regression'])
    args = parser.parse_args()
    
    run_pipeline(args.data_path, args.model_type)
