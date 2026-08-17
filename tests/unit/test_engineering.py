import pandas as pd
from src.features.engineering import create_features, separate_features_target

def test_create_features():
    data = [{
        "Age": 30, "MonthlyIncome": 6000, "YearsAtCompany": 6, 
        "JobSatisfaction": 3, "EnvironmentSatisfaction": 4, "RelationshipSatisfaction": 2,
        "YearsSinceLastPromotion": 2, "EmployeeCount": 1, "Attrition": "Yes"
    }]
    df = pd.DataFrame(data)
    
    engineered = create_features(df)
    
    assert "Income_to_Age_Ratio" in engineered.columns
    assert engineered["Income_to_Age_Ratio"].iloc[0] == 200.0
    
    assert "Tenure_to_Age_Ratio" in engineered.columns
    assert engineered["Tenure_to_Age_Ratio"].iloc[0] == 0.2
    
    assert "Satisfaction_Aggregate" in engineered.columns
    assert engineered["Satisfaction_Aggregate"].iloc[0] == 3.0
    
    assert "Promotion_Gap" in engineered.columns
    assert engineered["Promotion_Gap"].iloc[0] == 2 / 7
    
    assert "EmployeeCount" not in engineered.columns
    assert engineered["Attrition"].iloc[0] == 1

def test_separate_features_target():
    data = [{"Feature1": 1, "Feature2": 2, "Attrition": 1}]
    df = pd.DataFrame(data)
    
    X, y = separate_features_target(df)
    assert "Attrition" not in X.columns
    assert "Feature1" in X.columns
    assert y.name == "Attrition"
    assert len(X) == 1
    assert len(y) == 1
