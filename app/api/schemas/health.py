"""Health check response schema."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response returned by GET /health."""

    status: str = Field(..., description="Service health status", examples=["healthy"])
