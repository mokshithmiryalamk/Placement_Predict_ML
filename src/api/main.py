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


MAX_PREDICT_BODY_BYTES = 16384


class PayloadSizeLimitMiddleware:
    """Pure ASGI middleware to reject oversized POST /api/v1/predict payloads."""

    def __init__(self, app, max_bytes: int = MAX_PREDICT_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send) -> None:
        if (
            scope["type"] == "http"
            and scope.get("path") == "/api/v1/predict"
            and scope.get("method") == "POST"
        ):
            headers = dict(scope.get("headers", []))
            raw_len = headers.get(b"content-length")
            if raw_len and raw_len.isdigit() and int(raw_len) > self.max_bytes:
                response = JSONResponse(
                    status_code=413,
                    content={"detail": "Request payload exceeds maximum allowed size."},
                )
                await response(scope, receive, send)
                return

            total_bytes = 0
            buffered_messages = []
            more_body = True
            while more_body:
                message = await receive()
                if message["type"] == "http.request":
                    total_bytes += len(message.get("body", b""))
                    if total_bytes > self.max_bytes:
                        response = JSONResponse(
                            status_code=413,
                            content={
                                "detail": "Request payload exceeds maximum allowed size."
                            },
                        )
                        await response(scope, receive, send)
                        return
                buffered_messages.append(message)
                more_body = message.get("more_body", False)

            msg_iter = iter(buffered_messages)

            async def replay_receive():
                return next(msg_iter, {"type": "http.disconnect"})

            await self.app(scope, replay_receive, send)
            return

        await self.app(scope, receive, send)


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
    app.add_middleware(PayloadSizeLimitMiddleware, max_bytes=MAX_PREDICT_BODY_BYTES)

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
    async def health_check(request: Request) -> JSONResponse:
        """Report service health and return 503 when model is not ready."""
        pred: PlacementPredictor = request.app.state.predictor
        ready = pred.is_ready
        body = HealthResponse(
            status="healthy" if ready else "degraded",
            model_loaded=ready,
            model_version=pred.model_version if ready else None,
        )
        return JSONResponse(
            status_code=200 if ready else 503,
            content=body.model_dump(),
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
