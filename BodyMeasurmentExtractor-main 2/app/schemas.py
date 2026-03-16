"""Request and response models for the API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class MeasurementResponse(BaseModel):
    height_cm: float = Field(..., description="Calculated height of the person in cm.")
    shoulder_width_cm: float = Field(
        ...,
        description="Calculated shoulder span in cm.",
    )
    chest_cm: float = Field(..., description="Calculated chest girth in cm.")
    waist_cm: float = Field(..., description="Calculated waist girth in cm.")
    hip_cm: float = Field(..., description="Calculated hip girth in cm.")
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Reliability score for the extracted measurements.",
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="List of assumptions taken into account during the calculation process.",
    )


class HealthResponse(BaseModel):
    status: str = Field(..., description="Current status of the health check.")


class ErrorResponse(BaseModel):
    detail: str = Field(..., description="Description of the error that occurred.")
