import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV

def build_model_pipeline(preprocessor, model_type: str = 'xgboost', random_state: int = 42) -> Pipeline:
    """Builds a scikit-learn pipeline with preprocessor and selected model."""
    if model_type == 'logistic_regression':
        # Class weights to handle class imbalance securely without data leakage (unlike SMOTE)
        model = LogisticRegression(class_weight='balanced', random_state=random_state, max_iter=1000)
    elif model_type == 'random_forest':
        model = RandomForestClassifier(class_weight='balanced', random_state=random_state)
    elif model_type == 'xgboost':
        # scale_pos_weight is used for class imbalance in XGBoost
        model = XGBClassifier(random_state=random_state, use_label_encoder=False, eval_metric='logloss', scale_pos_weight=5.0)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
        
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', model)
    ])
    
    return pipeline

def hyperparameter_optimization(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series, model_type: str = 'xgboost'):
    """Performs hyperparameter optimization using RandomizedSearchCV."""
    if model_type == 'xgboost':
        param_distributions = {
            'classifier__n_estimators': [100, 200, 300],
            'classifier__max_depth': [3, 4, 5, 6],
            'classifier__learning_rate': [0.01, 0.05, 0.1, 0.2]
        }
    elif model_type == 'random_forest':
        param_distributions = {
            'classifier__n_estimators': [100, 200, 500],
            'classifier__max_depth': [None, 10, 20, 30],
            'classifier__min_samples_split': [2, 5, 10]
        }
    elif model_type == 'logistic_regression':
        param_distributions = {
            'classifier__C': [0.01, 0.1, 1.0, 10.0]
        }
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_distributions,
        n_iter=10,
        cv=5,
        scoring='f1',
        random_state=42,
        n_jobs=-1
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_
