import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from typing import List, Optional

class EmployeeDataSchema(BaseModel):
    model_config = ConfigDict(extra='ignore')
    
    Age: int = Field(ge=18, le=100)
    Attrition: str
    BusinessTravel: str
    DailyRate: int = Field(ge=0)
    Department: str
    DistanceFromHome: int = Field(ge=0)
    Education: int = Field(ge=1, le=5)
    EducationField: str
    EmployeeCount: int
    EmployeeNumber: int
    EnvironmentSatisfaction: int = Field(ge=1, le=4)
    Gender: str
    HourlyRate: int = Field(ge=0)
    JobInvolvement: int = Field(ge=1, le=4)
    JobLevel: int = Field(ge=1, le=5)
    JobRole: str
    JobSatisfaction: int = Field(ge=1, le=4)
    MaritalStatus: str
    MonthlyIncome: int = Field(ge=0)
    MonthlyRate: int = Field(ge=0)
    NumCompaniesWorked: int = Field(ge=0)
    Over18: str
    OverTime: str
    PercentSalaryHike: int = Field(ge=0)
    PerformanceRating: int = Field(ge=1, le=4)
    RelationshipSatisfaction: int = Field(ge=1, le=4)
    StandardHours: int = Field(ge=0)
    StockOptionLevel: int = Field(ge=0, le=3)
    TotalWorkingYears: int = Field(ge=0)
    TrainingTimesLastYear: int = Field(ge=0)
    WorkLifeBalance: int = Field(ge=1, le=4)
    YearsAtCompany: int = Field(ge=0)
    YearsInCurrentRole: int = Field(ge=0)
    YearsSinceLastPromotion: int = Field(ge=0)
    YearsWithCurrManager: int = Field(ge=0)

import logging

logger = logging.getLogger(__name__)

def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validates a pandas DataFrame against the EmployeeDataSchema.
    Logs errors if any rows are invalid.
    """
    valid_rows = []
    errors = []
    
    for idx, row in df.iterrows():
        try:
            # Validate row
            valid_row = EmployeeDataSchema(**row.to_dict())
            valid_rows.append(valid_row.model_dump())
        except ValidationError as e:
            errors.append(f"Row {idx} failed validation: {e}")
            
    if errors:
        logger.error(f"Data validation failed for {len(errors)} rows. Showing first 5 errors:")
        for err in errors[:5]:
            logger.error(err)
        raise ValueError(f"Dataset contains {len(errors)} invalid rows.")
        
    logger.info(f"Data validation passed for all {len(valid_rows)} rows.")
    return pd.DataFrame(valid_rows)

def load_data(file_path: str) -> pd.DataFrame:
    """Loads and validates raw data."""
    df = pd.read_csv(file_path)
    return validate_dataset(df)
