import pandas as pd
import pytest
from src.data.validation import validate_dataset

def test_validate_dataset_valid():
    data = [{
        "Age": 30, "Attrition": "No", "BusinessTravel": "Travel_Rarely",
        "DailyRate": 800, "Department": "Sales", "DistanceFromHome": 5,
        "Education": 3, "EducationField": "Medical", "EmployeeCount": 1,
        "EmployeeNumber": 100, "EnvironmentSatisfaction": 3, "Gender": "Male",
        "HourlyRate": 80, "JobInvolvement": 3, "JobLevel": 2, "JobRole": "Executive",
        "JobSatisfaction": 3, "MaritalStatus": "Single", "MonthlyIncome": 5000,
        "MonthlyRate": 15000, "NumCompaniesWorked": 2, "Over18": "Y", "OverTime": "No",
        "PercentSalaryHike": 15, "PerformanceRating": 3, "RelationshipSatisfaction": 3,
        "StandardHours": 80, "StockOptionLevel": 1, "TotalWorkingYears": 10,
        "TrainingTimesLastYear": 2, "WorkLifeBalance": 3, "YearsAtCompany": 5,
        "YearsInCurrentRole": 3, "YearsSinceLastPromotion": 1, "YearsWithCurrManager": 2
    }]
    df = pd.DataFrame(data)
    validated_df = validate_dataset(df)
    assert len(validated_df) == 1

def test_validate_dataset_invalid():
    data = [{
        "Age": 10,  # Invalid: below 18
        "Attrition": "No", "BusinessTravel": "Travel_Rarely",
        "DailyRate": -10, # Invalid: below 0
        "Department": "Sales", "DistanceFromHome": 5,
        "Education": 3, "EducationField": "Medical", "EmployeeCount": 1,
        "EmployeeNumber": 100, "EnvironmentSatisfaction": 3, "Gender": "Male",
        "HourlyRate": 80, "JobInvolvement": 3, "JobLevel": 2, "JobRole": "Executive",
        "JobSatisfaction": 3, "MaritalStatus": "Single", "MonthlyIncome": 5000,
        "MonthlyRate": 15000, "NumCompaniesWorked": 2, "Over18": "Y", "OverTime": "No",
        "PercentSalaryHike": 15, "PerformanceRating": 3, "RelationshipSatisfaction": 3,
        "StandardHours": 80, "StockOptionLevel": 1, "TotalWorkingYears": 10,
        "TrainingTimesLastYear": 2, "WorkLifeBalance": 3, "YearsAtCompany": 5,
        "YearsInCurrentRole": 3, "YearsSinceLastPromotion": 1, "YearsWithCurrManager": 2
    }]
    df = pd.DataFrame(data)
    with pytest.raises(ValueError, match="Dataset contains 1 invalid rows"):
        validate_dataset(df)
