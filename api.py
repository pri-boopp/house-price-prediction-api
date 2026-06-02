"""
FastAPI — House Price Prediction API
Production-ready with validation, error handling, and health checks.

Run: uvicorn api:app --host 0.0.0.0 --port 8000 --workers 4
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
import logging
import time
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="House Price Prediction API",
    description="ML-powered real estate price predictions using XGBoost",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Model loading (singleton on startup) ─────────────────────────────────

MODEL = None
FEATURE_NAMES = None

@app.on_event("startup")
async def load_model():
    global MODEL, FEATURE_NAMES
    model_path = Path("models/best_model.pkl")
    if not model_path.exists():
        logger.warning("⚠️  Model not found. Run train_pipeline.py first.")
        return
    artifact = joblib.load(model_path)
    MODEL = artifact["model"]
    FEATURE_NAMES = artifact["feature_names"]
    logger.info(f"✅ Model loaded: {artifact['model_name']}")


# ── Request / Response Schemas ─────────────────────────────────────────────

class PredictionRequest(BaseModel):
    size_sqft: float = Field(..., gt=0, example=2000, description="Size in square feet")
    bedrooms: int = Field(..., ge=0, le=20, example=3)
    bathrooms: int = Field(..., ge=0, le=20, example=2)
    year_built: int = Field(..., ge=1800, le=2025, example=2005)
    condition: str = Field(..., example="Good", description="Poor | Fair | Good | New")
    location: str = Field(..., example="CityA", description="CityA | CityB | CityC | CityD")
    date_sold: Optional[str] = Field(None, example="2024-06-15",
                                      description="ISO date. Defaults to today.")

    @validator("condition")
    def validate_condition(cls, v):
        valid = {"Poor", "Fair", "Good", "New"}
        if v not in valid:
            raise ValueError(f"condition must be one of {valid}")
        return v

    @validator("location")
    def validate_location(cls, v):
        valid = {"CityA", "CityB", "CityC", "CityD"}
        if v not in valid:
            raise ValueError(f"location must be one of {valid}")
        return v


class PredictionResponse(BaseModel):
    predicted_price: float
    predicted_price_formatted: str
    confidence_interval_low: float
    confidence_interval_high: float
    model_version: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    timestamp: str


# ── Feature reconstruction (must match training pipeline) ─────────────────

def build_feature_vector(req: PredictionRequest) -> pd.DataFrame:
    """Reconstruct the exact same feature vector used during training."""
    condition_map = {"Poor": 0, "Fair": 1, "Good": 2, "New": 3}

    if req.date_sold:
        sold_date = pd.to_datetime(req.date_sold)
    else:
        sold_date = pd.Timestamp.now()

    sold_year  = sold_date.year
    sold_month = sold_date.month
    age_at_sale = sold_year - req.year_built
    size_per_bed = req.size_sqft / max(req.bedrooms, 1)
    bath_bed_ratio = req.bathrooms / max(req.bedrooms, 1)
    condition_ord = condition_map.get(req.condition, 1)

    # Location dummies (CityA is the dropped reference; CityB, CityC, CityD remain)
    loc_CityB = 1 if req.location == "CityB" else 0
    loc_CityC = 1 if req.location == "CityC" else 0
    loc_CityD = 1 if req.location == "CityD" else 0

    data = {
        "Size":          req.size_sqft,
        "Bedrooms":      req.bedrooms,
        "Bathrooms":     req.bathrooms,
        "Year Built":    req.year_built,
        "sold_year":     sold_year,
        "sold_month":    sold_month,
        "age_at_sale":   age_at_sale,
        "size_per_bed":  size_per_bed,
        "bath_bed_ratio": bath_bed_ratio,
        "condition_ord": condition_ord,
        "loc_CityB":     loc_CityB,
        "loc_CityC":     loc_CityC,
        "loc_CityD":     loc_CityD,
    }

    df = pd.DataFrame([data])

    # Align to training feature order (handles any column order differences)
    if FEATURE_NAMES:
        for col in FEATURE_NAMES:
            if col not in df.columns:
                df[col] = 0
        df = df[FEATURE_NAMES]

    return df


# ── Endpoints ──────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    return HealthResponse(
        status="healthy",
        model_loaded=MODEL is not None,
        timestamp=datetime.utcnow().isoformat(),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_price(request: PredictionRequest):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train the model first.")

    start = time.perf_counter()

    try:
        X = build_feature_vector(request)
        prediction = float(MODEL.predict(X)[0])

        # Simple confidence interval: ±10% (replace with proper quantile regression in v2)
        ci_low  = prediction * 0.90
        ci_high = prediction * 1.10

        latency_ms = (time.perf_counter() - start) * 1000

        return PredictionResponse(
            predicted_price=round(prediction, 2),
            predicted_price_formatted=f"${prediction:,.0f}",
            confidence_interval_low=round(ci_low, 0),
            confidence_interval_high=round(ci_high, 0),
            model_version="xgboost-v1.0",
            latency_ms=round(latency_ms, 2),
        )
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", tags=["Prediction"])
async def predict_batch(requests: list[PredictionRequest]):
    """Batch prediction for multiple properties (up to 1000)."""
    if len(requests) > 1000:
        raise HTTPException(status_code=400, detail="Max 1000 properties per batch.")
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    start = time.perf_counter()
    frames = [build_feature_vector(r) for r in requests]
    X_batch = pd.concat(frames, ignore_index=True)
    predictions = MODEL.predict(X_batch).tolist()
    latency_ms = (time.perf_counter() - start) * 1000

    return {
        "predictions": [round(p, 0) for p in predictions],
        "count": len(predictions),
        "latency_ms": round(latency_ms, 2),
    }


@app.get("/features", tags=["System"])
async def get_feature_names():
    """Returns features the model was trained on."""
    return {"features": FEATURE_NAMES or []}
