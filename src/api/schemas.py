"""Pydantic request and response schemas for the Placement Prediction API."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

SupportedBranch = Literal["CSE", "IT", "ECE", "EEE", "Mechanical", "Civil"]


class PredictionRequest(BaseModel):
    """Validated 8-feature candidate profile matching the ML training contract."""

    model_config = ConfigDict(extra="forbid")

    branch: SupportedBranch = Field(
        ...,
        description="Engineering discipline (one of 6 supported branches).",
    )
    college_tier: StrictInt = Field(
        ...,
        ge=1,
        le=3,
        description="Institutional tier (1, 2, or 3).",
    )
    cgpa: float = Field(
        ...,
        ge=5.0,
        le=10.0,
        description="Cumulative Grade Point Average (5.0 to 10.0).",
    )
    backlogs: StrictInt = Field(
        ...,
        ge=0,
        le=5,
        description="Active academic backlogs count (0 to 5).",
    )
    coding_skill_score: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Coding assessment score (0 to 100).",
    )
    communication_skill_score: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Communication skill score (0 to 100).",
    )
    internships_count: StrictInt = Field(
        ...,
        ge=0,
        le=8,
        description="Number of completed internships (0 to 8).",
    )
    projects_count: StrictInt = Field(
        ...,
        ge=0,
        le=9,
        description="Number of major projects completed (0 to 9).",
    )

    @field_validator("cgpa", "coding_skill_score", "communication_skill_score")
    @classmethod
    def check_finite_float(cls, value: float) -> float:
        """Reject NaN or infinite floating-point values."""
        if not math.isfinite(value):
            raise ValueError("Value must be a finite number.")
        return float(value)


class PredictionResponse(BaseModel):
    """Stateless prediction response from the serialized LightGBM classifier."""

    status: Literal["success"]
    model_version: str
    predicted_class: int = Field(
        ...,
        description="0 = Not Placed, 1 = Placed.",
    )
    predicted_label: Literal["Not Placed", "Placed"]
    class_probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model probability for the returned predicted_class.",
    )
    placement_probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model probability for class 1 (Placed).",
    )
    schema_version: str


class HealthResponse(BaseModel):
    """Service readiness and model availability status."""

    status: Literal["healthy", "degraded"]
    model_loaded: bool
    model_version: str | None
