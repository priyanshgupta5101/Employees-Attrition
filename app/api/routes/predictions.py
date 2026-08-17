from fastapi import APIRouter, Depends
from app.schemas.prediction import PredictionRequest, PredictionResponse
from app.services.prediction_service import prediction_service

router = APIRouter()

@router.post("/predict", response_model=PredictionResponse)
async def predict_attrition(request: PredictionRequest):
    """
    Predicts the risk of attrition for a given employee profile.
    Provides probability, prediction based on optimized threshold, and SHAP explanation.
    Note: This is a decision-support tool. Human oversight is required.
    """
    return prediction_service.predict(request)
