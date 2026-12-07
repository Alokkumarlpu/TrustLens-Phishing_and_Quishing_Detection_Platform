"""Request/response models for the HTTP API."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

DISCLAIMER = (
    "TrustLens gives a risk estimate, not a legal judgement. "
    "Analysis coverage is not the same as confidence."
)


class UrlScanRequest(BaseModel):
    url: str = Field(min_length=1, max_length=4096)


class ScanCreated(BaseModel):
    scan_id: uuid.UUID
    status: str
    poll_url: str


class LayerOut(BaseModel):
    layer: str
    status: str
    features: dict[str, Any]
    flags: list[str]
    duration_ms: int | None


class ScanOut(BaseModel):
    scan_id: uuid.UUID
    input_type: str | None
    input_value: str | None
    status: str | None
    score: int | None
    verdict: str | None
    reasons: list[str]
    coverage: list[str]
    model_version: str | None
    created_at: datetime | None
    layers: list[LayerOut]
    disclaimer: str = DISCLAIMER


class HistoryItem(BaseModel):
    scan_id: uuid.UUID
    input_type: str | None
    input_value: str | None
    status: str | None
    score: int | None
    verdict: str | None
    created_at: datetime | None


class HistoryOut(BaseModel):
    items: list[HistoryItem]
    page: int
    page_size: int
    total: int


class FeedbackIn(BaseModel):
    scan_id: uuid.UUID
    feedback_type: str | None = Field(default=None, max_length=30)
    comment: str | None = Field(default=None, max_length=5000)


class FeedbackOut(BaseModel):
    feedback_id: uuid.UUID
    scan_id: uuid.UUID | None
    created_at: datetime | None


class HealthOut(BaseModel):
    status: str
    model_version: str
