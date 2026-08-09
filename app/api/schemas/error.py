"""Shared API error response schema.

Used only to document the existing structured error responses in the
OpenAPI schema. It does not change runtime error behavior.
"""

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    """Standard error response body returned for non-2xx status codes."""

    detail: str = Field(..., description="Human-readable description of the error")
