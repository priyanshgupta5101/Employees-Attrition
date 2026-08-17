import pandas as pd
from typing import Tuple

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates new meaningful business features for attrition prediction.
    Features:
    - Income_to_Age_Ratio: Indicates relative compensation considering age.
    - Tenure_to_Age_Ratio: Indicates loyalty / proportion of life spent at company.
    - Satisfaction_Aggregate: Average of various satisfaction metrics.
    - Promotion_Gap: Years since last promotion relative to tenure.
    """
    df_engineered = df.copy()
    
    # Drop irrelevant columns safely (EmployeeCount, EmployeeNumber, Over18, StandardHours usually have single value or are IDs)
    cols_to_drop = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]
    df_engineered = df_engineered.drop(columns=[col for col in cols_to_drop if col in df_engineered.columns])
    
    # 1. Income_to_Age_Ratio
    df_engineered['Income_to_Age_Ratio'] = df_engineered['MonthlyIncome'] / df_engineered['Age']
    
    # 2. Tenure_to_Age_Ratio
    df_engineered['Tenure_to_Age_Ratio'] = df_engineered['YearsAtCompany'] / df_engineered['Age']
    
    # 3. Satisfaction_Aggregate
    satisfaction_cols = ['JobSatisfaction', 'EnvironmentSatisfaction', 'RelationshipSatisfaction']
    if all(col in df_engineered.columns for col in satisfaction_cols):
        df_engineered['Satisfaction_Aggregate'] = df_engineered[satisfaction_cols].mean(axis=1)
        
    # 4. Promotion_Gap
    # Avoid division by zero by adding a small epsilon or handling cases
    df_engineered['Promotion_Gap'] = df_engineered['YearsSinceLastPromotion'] / (df_engineered['YearsAtCompany'] + 1)
    
    # Convert Attrition to binary if it's string
    if 'Attrition' in df_engineered.columns and df_engineered['Attrition'].dtype == object:
        df_engineered['Attrition'] = df_engineered['Attrition'].map({'Yes': 1, 'No': 0})
        
    return df_engineered

def separate_features_target(df: pd.DataFrame, target_col: str = 'Attrition') -> Tuple[pd.DataFrame, pd.Series]:
    """Separates features and target variable."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y
