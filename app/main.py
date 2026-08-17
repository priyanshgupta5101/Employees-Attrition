from fastapi import FastAPI
from app.api.routes import predictions

app = FastAPI(
    title="Employee Attrition Prediction & Explainability Platform",
    description="This is a decision-support and workforce analytics system, not an automated employment decision system.",
    version="1.0.0"
)

app.include_router(predictions.router, prefix="/api/v1", tags=["predictions"])

@app.get("/api/v1/health")
async def health_check():
    return {"status": "ok"}
