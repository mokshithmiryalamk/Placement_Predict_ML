"""Stateless FastAPI inference server for Placement Prediction."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.inference import ModelNotReadyError, PlacementPredictor
from src.api.schemas import HealthResponse, PredictionRequest, PredictionResponse

DEFAULT_ALLOWED_ORIGINS = ",".join(
    [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:8080",
        "http://127.0.0.1:8080",
    ]
)


def get_allowed_origins() -> list[str]:
    """Parse comma-separated CORS origins from environment."""
    raw = os.getenv("ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS)
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def create_app(predictor: PlacementPredictor | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    active_predictor = predictor or PlacementPredictor()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not active_predictor.is_ready:
            active_predictor.load()
        app.state.predictor = active_predictor
        yield

    app = FastAPI(
        title="Placement Prediction Inference API",
        version="1.0.0",
        description="Stateless LightGBM inference backend for the Placement Prediction console.",
        lifespan=lifespan,
    )
    app.state.predictor = active_predictor

    app.add_middleware(
        CORSMiddleware,
        allow_origins=get_allowed_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    @app.exception_handler(RequestValidationError)
    async def safe_validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Return JSON-compliant 422 details even if input contained NaN/Infinity."""
        sanitized_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "Invalid input.")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={"detail": sanitized_errors},
        )

    @app.exception_handler(Exception)
    async def safe_unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        """Return safe generic error without exposing stack traces or file paths."""
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error during request processing."},
        )

    @app.get("/health", response_model=HealthResponse, tags=["Health"])
    async def health_check(request: Request) -> HealthResponse:
        """Report service health and whether the ML model artifact is loaded."""
        pred: PlacementPredictor = request.app.state.predictor
        ready = pred.is_ready
        return HealthResponse(
            status="healthy" if ready else "degraded",
            model_loaded=ready,
            model_version=pred.model_version if ready else None,
        )

    @app.post("/api/v1/predict", response_model=PredictionResponse, tags=["Inference"])
    async def predict_placement(
        payload: PredictionRequest, request: Request
    ) -> PredictionResponse:
        """Execute stateless LightGBM placement prediction for a candidate profile."""
        pred: PlacementPredictor = request.app.state.predictor
        try:
            result = pred.predict(payload)
            return PredictionResponse(**result)
        except ModelNotReadyError as exc:
            raise HTTPException(
                status_code=503,
                detail="Prediction model is currently unavailable.",
            ) from exc

    return app


app = create_app()
